"""VGG16 feature-distribution loss used by the GS2CI fine stage."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models


def _load_vgg16_pretrained() -> nn.Module:
    """Load the ImageNet-pretrained VGG16 model across torchvision versions."""

    try:
        from torchvision.models import VGG16_Weights

        return models.vgg16(weights=VGG16_Weights.IMAGENET1K_V1)
    except (ImportError, AttributeError):
        return models.vgg16(pretrained=True)


class VGG16DISTSLoss(nn.Module):
    """Compute the fixed two-layer DISTS-style loss used by GS2CI."""

    def __init__(self, device: str = "cuda") -> None:
        super().__init__()
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("The GS2CI fine stage requires a CUDA device.")

        self.device = torch.device(device)
        self.dtype = torch.float32
        self.alpha_2 = 0.5
        self.beta_2 = 0.5
        self.alpha_3 = 0.5
        self.beta_3 = 0.5
        self.c1 = 1e-6
        self.c2 = 1e-6

        vgg = _load_vgg16_pretrained()
        self.features = nn.Sequential(*list(vgg.features.children())[:16])
        self.features.requires_grad_(False)
        self.features.eval()

        self.register_buffer(
            "mean",
            torch.tensor([0.485, 0.456, 0.406], dtype=self.dtype).view(1, 3, 1, 1),
        )
        self.register_buffer(
            "std",
            torch.tensor([0.229, 0.224, 0.225], dtype=self.dtype).view(1, 3, 1, 1),
        )
        self.to(self.device, dtype=self.dtype)

    def train(self, mode: bool = True) -> "VGG16DISTSLoss":
        """Keep the frozen VGG feature extractor in evaluation mode."""

        super().train(mode)
        self.features.eval()
        return self

    def _preprocess(self, image: torch.Tensor) -> torch.Tensor:
        image = image.to(self.device, dtype=self.dtype, non_blocking=True)
        if image.ndim != 4:
            raise ValueError(f"Expected a four-dimensional RGB batch, got {tuple(image.shape)}")
        if image.shape[-1] == 3:
            image = image.permute(0, 3, 1, 2).contiguous()
        elif image.shape[1] != 3:
            raise ValueError(f"Expected RGB channels, got {tuple(image.shape)}")
        if image.shape[-2:] != (224, 224):
            image = F.interpolate(image, size=(224, 224), mode="bilinear", align_corners=False)
        return (image - self.mean) / self.std

    @torch.no_grad()
    def _extract_features(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the frozen relu2_2 and relu3_3 features."""

        feature = self._preprocess(image)
        relu2_2 = None
        relu3_3 = None
        for index, layer in enumerate(self.features):
            feature = layer(feature)
            if index == 8:
                relu2_2 = feature
            elif index == 15:
                relu3_3 = feature
        if relu2_2 is None or relu3_3 is None:
            raise RuntimeError("VGG16 feature extraction did not reach the required layers")
        return relu2_2, relu3_3

    def _layer_loss(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
        alpha: float,
        beta: float,
    ) -> torch.Tensor:
        batch, channels, _, _ = prediction.shape
        prediction = prediction.reshape(batch, channels, -1)
        target = target.reshape(batch, channels, -1)

        prediction_mean = prediction.mean(dim=2)
        target_mean = target.mean(dim=2)
        prediction_std = prediction.std(dim=2)
        target_std = target.std(dim=2)
        covariance = (
            (prediction - prediction_mean.unsqueeze(2))
            * (target - target_mean.unsqueeze(2))
        ).mean(dim=2)

        texture_similarity = (
            2 * prediction_mean * target_mean + self.c1
        ) / (prediction_mean.square() + target_mean.square() + self.c1)
        structure_similarity = (2 * covariance + self.c2) / (
            prediction_std.square() + target_std.square() + self.c2
        )
        texture_loss = beta * (1 - texture_similarity.mean(dim=1))
        structure_loss = alpha * (1 - structure_similarity.mean(dim=1))
        return (texture_loss + structure_loss).mean()

    def forward(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        prediction_2, prediction_3 = self._extract_features(prediction)
        target_2, target_3 = self._extract_features(target)
        return self._layer_loss(
            prediction_2, target_2, self.alpha_2, self.beta_2
        ) + self._layer_loss(prediction_3, target_3, self.alpha_3, self.beta_3)
