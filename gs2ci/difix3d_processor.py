"""
Simplified DiFix3D processor for pseudo-view GT generation.

Adapted from CoherentGS's DiFix3D integration:
https://github.com/PotatoBigRoom/CoherentGS/blob/268e77aad7195b1382292b154b12c11754fc8df3/simple_deblur_difix.py

Changes include extracting the processor from the training runner, removing
SACN quality scoring, and adding GS2CI-specific tensor, seed, and dependency
handling. See THIRD_PARTY_NOTICES for attribution and license details.
"""
import numpy as np
import torch
from typing import List, Optional
from PIL import Image

_DIFIX3D_IMPORT_ERROR = None
try:
    from gs2ci.pipeline_difix import DifixPipeline
    DIFIX3D_AVAILABLE = True
except Exception as _e1:
    try:
        from diffusers import DiffusionPipeline as DifixPipeline
        DIFIX3D_AVAILABLE = True
        print(f"[DiFix3D] Warning: gs2ci.pipeline_difix import failed ({_e1}), using diffusers.DiffusionPipeline fallback")
    except Exception as _e2:
        DIFIX3D_AVAILABLE = False
        _DIFIX3D_IMPORT_ERROR = f"pipeline_difix: {_e1} | diffusers fallback: {_e2}"
        print(f"[DiFix3D] ERROR: All pipeline imports failed! {_DIFIX3D_IMPORT_ERROR}")


def _patch_diffusers_peft_adapter_mixin() -> None:
    """Make local DiFix VAE compatible with newer diffusers PEFT layout.

    The vendored DiFix VAE subclasses ``ModelMixin`` and calls
    ``self.add_adapter`` during initialization. In recent diffusers versions
    that method lives on ``PeftAdapterMixin`` instead of ``ModelMixin``.
    The vendored DiFix UNet also monkey-patches ``BasicTransformerBlock`` with
    an older forward implementation that reads legacy normalization flags.
    """
    try:
        from diffusers.loaders import PeftAdapterMixin
        from diffusers.models.attention import BasicTransformerBlock
        from diffusers.models.modeling_utils import ModelMixin
    except Exception as exc:
        print(f"[DiFix3D] Warning: failed to prepare PEFT adapter compatibility: {exc}")
        return

    for name in ("add_adapter", "set_adapter", "enable_adapters", "disable_adapters", "active_adapters"):
        if not hasattr(ModelMixin, name) and hasattr(PeftAdapterMixin, name):
            setattr(ModelMixin, name, getattr(PeftAdapterMixin, name))

    if not hasattr(ModelMixin, "_hf_peft_config_loaded"):
        ModelMixin._hf_peft_config_loaded = False

    norm_flag_map = {
        "use_ada_layer_norm": lambda self: getattr(self, "norm_type", None) == "ada_norm",
        "use_ada_layer_norm_zero": lambda self: getattr(self, "norm_type", None) == "ada_norm_zero",
        "use_layer_norm": lambda self: getattr(self, "norm_type", None) in {"layer_norm", "layer_norm_i2vgen"},
        "use_ada_layer_norm_continuous": lambda self: getattr(self, "norm_type", None) == "ada_norm_continuous",
        "use_ada_layer_norm_single": lambda self: getattr(self, "norm_type", None) == "ada_norm_single",
    }
    for name, getter in norm_flag_map.items():
        if not hasattr(BasicTransformerBlock, name):
            setattr(BasicTransformerBlock, name, property(getter))


class DiFix3DProcessor:
    """Simplified DiFix3D processor for enhancing rendered views."""

    def __init__(
        self,
        model_name: str = "nvidia/difix_ref",
        device: str = "cuda",
        seed: Optional[int] = None,
    ):
        self.device = device
        self.model_name = model_name
        self.pipeline = None
        self.enabled = DIFIX3D_AVAILABLE
        self.seed = seed

        if self.enabled:
            self._initialize_pipeline()

    def _initialize_pipeline(self):
        try:
            # Pre-import peft so HuggingFace model loading can find it (required by nvidia/difix_ref)
            import peft  # noqa: F401
            _patch_diffusers_peft_adapter_mixin()
            self.pipeline = DifixPipeline.from_pretrained(
                self.model_name,
                trust_remote_code=True,
            )
            self.pipeline.to(self.device)
            print(f"[DiFix3D] Pipeline loaded: {self.model_name}")
        except Exception as e:
            print(f"[DiFix3D] Failed to load pipeline: {e}")
            import sys
            sys.exit(1)

    def _ensure_tensor_format(self, image_tensor: torch.Tensor):
        if image_tensor.dim() == 4:
            original_size = (image_tensor.shape[1], image_tensor.shape[2])
            tensor = image_tensor.squeeze(0)
        elif image_tensor.dim() == 3:
            original_size = (image_tensor.shape[0], image_tensor.shape[1])
            tensor = image_tensor
        else:
            raise ValueError(f"Unsupported tensor dims: {image_tensor.shape}")
        if tensor.shape[-1] != 3:
            raise ValueError(f"Expected 3 channels, got {tensor.shape[-1]}")
        return tensor, original_size

    @torch.no_grad()
    def process_image(
        self,
        image_tensor: torch.Tensor,
        prompt: str = "remove degradation",
        num_inference_steps: int = 1,
        timesteps: List[int] = [199],
        guidance_scale: float = 0.0,
        ref_image: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Enhance a rendered view using DiFix3D.

        Args:
            image_tensor: Rendered image [H, W, 3] or [1, H, W, 3], values in [0, 1].
            prompt: Text prompt for DiFix3D.
            num_inference_steps: Number of diffusion steps.
            timesteps: Timestep schedule.
            guidance_scale: Classifier-free guidance scale.
            ref_image: Optional reference image tensor [H, W, 3].

        Returns:
            Enhanced image tensor, same shape as input.
        """
        if not self.enabled or self.pipeline is None:
            return image_tensor

        try:
            input_tensor, original_size = self._ensure_tensor_format(image_tensor)
            input_tensor = torch.clamp(input_tensor, 0.0, 1.0)

            image_np = (input_tensor.cpu().numpy() * 255).astype(np.uint8)
            input_image = Image.fromarray(image_np)

            if ref_image is not None:
                ref_tensor, _ = self._ensure_tensor_format(ref_image)
                ref_tensor = torch.clamp(ref_tensor, 0.0, 1.0)
                ref_np = (ref_tensor.cpu().numpy() * 255).astype(np.uint8)
                ref_image_pil = Image.fromarray(ref_np)
                if input_image.size != ref_image_pil.size:
                    ref_image_pil = ref_image_pil.resize(
                        input_image.size, Image.Resampling.LANCZOS
                    )
            else:
                # DiFix3D pipeline requires ref_image for correct batch dimensions;
                # use the input image itself as the reference when none is provided.
                raise ValueError("Reference image is required for DiFix3D processing.")
                ref_image_pil = input_image.copy()

            generator = None
            if self.seed is not None:
                generator = torch.Generator(device=self.device).manual_seed(self.seed)

            output_image = self.pipeline(
                prompt=prompt,
                image=input_image,
                ref_image=ref_image_pil,
                num_inference_steps=num_inference_steps,
                timesteps=timesteps,
                guidance_scale=guidance_scale,
                generator=generator,
            ).images[0]

            # DiFix3D may change spatial dims (padding to multiples of 8);
            # resize back to original H×W when needed.
            if output_image.size != (original_size[1], original_size[0]):
                output_image = output_image.resize(
                    (original_size[1], original_size[0]), Image.Resampling.LANCZOS
                )

            output_np = np.array(output_image).astype(np.float32) / 255.0
            output_tensor = torch.from_numpy(output_np).to(image_tensor.device)

            if image_tensor.dim() == 4:
                output_tensor = output_tensor.unsqueeze(0)

            return output_tensor

        except Exception as e:
            print(f"[DiFix3D] Processing failed: {e}")
            return image_tensor
