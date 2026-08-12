"""
GS2CI densification strategy.

Extends gsplat's DefaultStrategy with neighborhood-based split selection,
maximum Gaussians cap, and opacity redistribution.
"""

from dataclasses import dataclass
import logging
from typing import Any, Dict, Tuple, Union

import torch
import torch.nn.functional as F
import numpy as np
from sklearn.neighbors import NearestNeighbors

from gsplat.strategy import DefaultStrategy
from gsplat.strategy.ops import duplicate, split
from gsplat.utils import normalized_quat_to_rotmat


LOGGER = logging.getLogger(__name__)


@dataclass
class GS2CIDefaultStrategy(DefaultStrategy):
    """GS2CI densification strategy.

    Extends DefaultStrategy with:
    - Neighborhood-based split selection using KNN opacity comparison
    - Maximum Gaussians cap that freezes at a configurable step
    - Opacity redistribution during split/duplicate
    - Screen-space gradient normalization
    """

    split_opacity_percentile: float = 0.05
    max_gaussians_step_threshold: int = 10000
    max_gaussians_limit: int = 100000000
    use_opacity_knn_split: bool = True
    use_gaussian_cap: bool = True
    use_revised_opacity: bool = True
    use_opacity_reset: bool = True

    @staticmethod
    def _sync_cuda():
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    def _sync_running_state_length(
        self,
        params: Union[Dict[str, torch.nn.Parameter], torch.nn.ParameterDict],
        state: Dict[str, Any],
        device: torch.device,
    ):
        """Keep per-Gaussian running buffers aligned with current parameters."""
        n_gaussian = len(params["means"])
        for key in ("grad2d", "count", "radii"):
            value = state.get(key)
            if value is None:
                if key == "radii" and self.refine_scale2d_stop_iter <= 0:
                    continue
                state[key] = torch.zeros(n_gaussian, device=device)
                continue
            if not isinstance(value, torch.Tensor) or value.shape[0] == n_gaussian:
                continue
            if value.shape[0] > n_gaussian:
                state[key] = value[:n_gaussian].contiguous()
                continue
            pad_shape = (n_gaussian - value.shape[0], *value.shape[1:])
            pad = torch.zeros(pad_shape, device=value.device, dtype=value.dtype)
            state[key] = torch.cat([value, pad], dim=0)

    @staticmethod
    def _validate_gaussian_param_lengths(
        params: Union[Dict[str, torch.nn.Parameter], torch.nn.ParameterDict],
        expected: int,
        context: str,
    ) -> None:
        """Fail on the CPU before a mismatched mask reaches a CUDA indexing kernel."""
        mismatched = {
            name: int(param.shape[0])
            for name, param in params.items()
            if param.ndim == 0 or int(param.shape[0]) != expected
        }
        if mismatched:
            raise RuntimeError(
                f"Gaussian parameter length mismatch {context}: "
                f"expected {expected}, got {mismatched}"
            )

    def step_post_backward(
        self,
        params: Union[Dict[str, torch.nn.Parameter], torch.nn.ParameterDict],
        optimizers: Dict[str, torch.optim.Optimizer],
        state: Dict[str, Any],
        step: int,
        info: Dict[str, Any],
        packed: bool = False,
    ):
        """Callback after loss.backward(). Handles densification and pruning."""
        if step >= self.refine_stop_iter:
            return

        self._update_state(params, state, info, packed=packed)

        if (
            step > self.refine_start_iter
            and step % self.refine_every == 0
        ):
            n_dupli, n_split = self._grow_gs(params, optimizers, state, step)
            self._sync_cuda()
            if self.verbose:
                LOGGER.info(
                    f"Step {step}: {n_dupli} GSs duplicated, {n_split} GSs split. "
                    f"Now having {len(params['means'])} GSs."
                )

            n_prune = self._prune_gs(params, optimizers, state, step)
            self._sync_cuda()
            if self.verbose:
                LOGGER.info(
                    f"Step {step}: {n_prune} GSs pruned. "
                    f"Now having {len(params['means'])} GSs."
                )

            state["grad2d"].zero_()
            state["count"].zero_()
            if self.refine_scale2d_stop_iter > 0:
                state["radii"].zero_()
            self._sync_cuda()
            torch.cuda.empty_cache()

        if self.use_opacity_reset and step % self.reset_every == 0:
            from gsplat.strategy.ops import reset_opa
            reset_opa(
                params=params,
                optimizers=optimizers,
                state=state,
                value=self.prune_opa * 2.0,
            )

    def _prune_gs(
        self,
        params: Union[Dict[str, torch.nn.Parameter], torch.nn.ParameterDict],
        optimizers: Dict[str, torch.optim.Optimizer],
        state: Dict[str, Any],
        step: int,
    ) -> int:
        from gsplat.strategy.ops import remove
        self._sync_running_state_length(params, state, params["means"].device)
        is_prune = torch.sigmoid(params["opacities"].flatten()) < self.prune_opa

        if step > self.reset_every:
            is_too_big = (
                torch.exp(params["scales"]).max(dim=-1).values
                > self.prune_scale3d * state["scene_scale"]
            )
            if step < self.refine_scale2d_stop_iter:
                is_too_big |= state["radii"] > self.prune_scale2d
            is_prune = is_prune | is_too_big

        n_prune = is_prune.sum().item()
        if n_prune > 0:
            remove(params=params, optimizers=optimizers, state=state, mask=is_prune)
        return n_prune

    def _update_state(
        self,
        params: Union[Dict[str, torch.nn.Parameter], torch.nn.ParameterDict],
        state: Dict[str, Any],
        info: Dict[str, Any],
        packed: bool = False,
    ):
        for key in ["width", "height", "n_cameras", "radii", "gaussian_ids", self.key_for_gradient]:
            assert key in info, f"{key} is required but missing."

        if self.absgrad:
            grads = info[self.key_for_gradient].absgrad.clone()
        else:
            grads = info[self.key_for_gradient].grad.clone()
        grads[..., 0] *= info["width"] / 2.0 * info["n_cameras"]
        grads[..., 1] *= info["height"] / 2.0 * info["n_cameras"]

        n_gaussian = len(list(params.values())[0])

        if state["grad2d"] is None:
            state["grad2d"] = torch.zeros(n_gaussian, device=grads.device)
        if state["count"] is None:
            state["count"] = torch.zeros(n_gaussian, device=grads.device)
        if self.refine_scale2d_stop_iter > 0 and state["radii"] is None:
            state["radii"] = torch.zeros(n_gaussian, device=grads.device)
        self._sync_running_state_length(params, state, grads.device)

        if packed:
            gs_ids = info["gaussian_ids"]
            radii = info["radii"].max(dim=-1).values
        else:
            sel = (info["radii"] > 0.0).all(dim=-1)
            gs_ids = torch.where(sel)[1]
            grads = grads[sel]
            radii = info["radii"][sel].max(dim=-1).values

        state["grad2d"].index_add_(0, gs_ids, grads.norm(dim=-1))
        state["count"].index_add_(0, gs_ids, torch.ones_like(gs_ids, dtype=torch.float32))
        if self.refine_scale2d_stop_iter > 0:
            state["radii"][gs_ids] = torch.maximum(
                state["radii"][gs_ids],
                radii / float(max(info["width"], info["height"])),
            )

    def _resolve_max_gaussians(self, current_num: int, state: dict, step: int) -> int:
        """Freeze the Gaussian count at the configured OSCAR gate step."""
        if not self.use_gaussian_cap:
            return self.max_gaussians_limit

        thresh = self.max_gaussians_step_threshold
        if step < thresh:
            return self.max_gaussians_limit
        if step == thresh:
            state["max_gaussians"] = current_num
            return current_num
        return state.get("max_gaussians", current_num)

    @torch.no_grad()
    def _grow_gs(
        self,
        params: Union[Dict[str, torch.nn.Parameter], torch.nn.ParameterDict],
        optimizers: Dict[str, torch.optim.Optimizer],
        state: Dict[str, Any],
        step: int,
    ) -> Tuple[int, int]:
        current_num_gaussians = len(params["means"])
        if current_num_gaussians == 0:
            if self.verbose:
                LOGGER.info("No Gaussians remain. Skipping grow.")
            return 0, 0

        self._sync_running_state_length(params, state, params["means"].device)
        max_gaussians = self._resolve_max_gaussians(current_num_gaussians, state, step)

        if current_num_gaussians >= max_gaussians:
            if self.verbose:
                LOGGER.info("Reached maximum Gaussians (%s). Skipping grow.", max_gaussians)
            return 0, 0

        opacities = torch.sigmoid(params["opacities"].flatten())
        count = state["count"]
        grads = state["grad2d"] / count.clamp_min(1)
        radii = state["radii"]
        device = grads.device

        scales = torch.exp(params["scales"])
        scale_max = scales.max(dim=-1).values

        if self.use_opacity_knn_split:
            k = max(1, int(len(opacities) * self.split_opacity_percentile))

            # Neighborhood-based split selection using KNN.
            opacities_np = opacities.cpu().numpy()
            means_np = params["means"].cpu().numpy()

            if len(means_np) < 2:
                is_high_opacity = torch.zeros_like(opacities, dtype=torch.bool)
            else:
                n_neighbors = min(4, len(means_np))
                nn_model = NearestNeighbors(
                    n_neighbors=n_neighbors,
                    algorithm="auto",
                    metric="euclidean",
                ).fit(means_np)
                _, indices = nn_model.kneighbors(means_np)

                all_neighbor_opacities = opacities_np[indices]
                neighbor_opacities = np.mean(all_neighbor_opacities, axis=1)

                neighbor_opacities_tensor = torch.tensor(neighbor_opacities, device=device)
                is_high_opacity = opacities > neighbor_opacities_tensor

                if is_high_opacity.sum() > k:
                    opacity_diff = opacities - neighbor_opacities_tensor
                    _, high_indices = torch.topk(opacity_diff, k)
                    is_high_opacity = torch.zeros_like(opacities, dtype=torch.bool)
                    is_high_opacity[high_indices] = True
        else:
            is_high_opacity = torch.zeros_like(opacities, dtype=torch.bool)

        is_grad_high = grads > self.grow_grad2d
        is_scale_large = scale_max > (self.grow_scale3d * state["scene_scale"])
        is_grad_scale = is_grad_high & is_scale_large

        is_split = is_high_opacity | is_grad_scale

        if step < self.refine_scale2d_stop_iter:
            is_split |= radii > self.grow_scale2d

        is_dupli = is_grad_high & (~is_scale_large)
        split_ids = torch.where(is_split)[0]
        dupli_ids = torch.where(is_dupli)[0]
        n_split = len(split_ids)
        n_dupli = len(dupli_ids)

        if current_num_gaussians + n_dupli > max_gaussians:
            dupli_ids = dupli_ids[: max_gaussians - current_num_gaussians]
            is_dupli = torch.zeros_like(is_dupli)
            is_dupli[dupli_ids] = True
            n_dupli = len(dupli_ids)
        if n_dupli > 0:
            num_before_duplicate = len(params["means"])
            if self.use_revised_opacity:
                self._duplicate_with_opacity_redistribution(params, optimizers, state, is_dupli)
            else:
                duplicate(params=params, optimizers=optimizers, state=state, mask=is_dupli)
            num_duplicated = len(params["means"]) - num_before_duplicate
            if num_duplicated != n_dupli:
                raise RuntimeError(
                    f"Duplicate count mismatch at step {step}: "
                    f"expected {n_dupli}, added {num_duplicated}"
                )

        remaining_slots = max_gaussians - len(params["means"])
        if remaining_slots <= 0:
            split_ids = split_ids[:0]
        else:
            split_ids = split_ids[:remaining_slots]

        current_num_gaussians = len(params["means"])
        self._validate_gaussian_param_lengths(
            params,
            current_num_gaussians,
            context=f"after duplicate at step {step}",
        )
        is_split = torch.zeros(current_num_gaussians, dtype=torch.bool, device=device)
        is_split[split_ids] = True
        n_split = len(split_ids)

        if n_split > 0:
            if self.use_revised_opacity:
                self._split_with_revised_opacity(params, optimizers, state, is_split)
            else:
                split(
                    params=params,
                    optimizers=optimizers,
                    state=state,
                    mask=is_split,
                    revised_opacity=False,
                )

        return n_dupli, n_split

    @torch.no_grad()
    def _duplicate_with_opacity_redistribution(self, params, optimizers, state, mask):
        """Duplicate Gaussians with opacity redistribution."""
        from gsplat.strategy.ops import _update_param_with_optimizer
        device = mask.device
        sel = torch.where(mask)[0]

        def param_fn(name, p):
            if name == "opacities":
                new_opacities = 1.0 - torch.sqrt(1.0 - torch.sigmoid(p[sel]))
                p[sel] = torch.logit(new_opacities)
            return torch.nn.Parameter(torch.cat([p, p[sel]]), requires_grad=p.requires_grad)

        def optimizer_fn(key, v):
            return torch.cat([v, torch.zeros((len(sel), *v.shape[1:]), device=device)])

        _update_param_with_optimizer(param_fn, optimizer_fn, params, optimizers)
        for k, v in state.items():
            if isinstance(v, torch.Tensor):
                state[k] = torch.cat((v, v[sel]))

    @torch.no_grad()
    def _split_with_revised_opacity(self, params, optimizers, state, mask):
        """Split Gaussians with revised opacity redistribution."""
        from gsplat.strategy.ops import _update_param_with_optimizer
        device = mask.device
        sel = torch.where(mask)[0]
        rest = torch.where(~mask)[0]

        scales = torch.exp(params["scales"][sel])
        quats = F.normalize(params["quats"][sel], dim=-1)
        rotmats = normalized_quat_to_rotmat(quats)
        samples = torch.einsum(
            "nij,nj,bnj->bni", rotmats, scales,
            torch.randn(2, len(scales), 3, device=device),
        )

        def param_fn(name, p):
            repeats = [2] + [1] * (p.dim() - 1)
            if name == "means":
                p_split = (p[sel] + samples).reshape(-1, 3)
            elif name == "scales":
                p_split = torch.log(scales / 1.6).repeat(2, 1)
            elif name == "opacities":
                new_opacities = 1.0 - torch.sqrt(1.0 - torch.sigmoid(p[sel]))
                p_split = torch.logit(new_opacities).repeat(repeats)
            else:
                p_split = p[sel].repeat(repeats)
            return torch.nn.Parameter(torch.cat([p[rest], p_split]), requires_grad=p.requires_grad)

        def optimizer_fn(key, v):
            v_split = torch.zeros((2 * len(sel), *v.shape[1:]), device=device)
            return torch.cat([v[rest], v_split])

        _update_param_with_optimizer(param_fn, optimizer_fn, params, optimizers)
        for k, v in state.items():
            if isinstance(v, torch.Tensor):
                repeats = [2] + [1] * (v.dim() - 1)
                v_new = v[sel].repeat(repeats)
                state[k] = torch.cat((v[rest], v_new))
