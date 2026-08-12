"""GS2CI configs."""

from nerfstudio.configs.base_config import ViewerConfig
from nerfstudio.data.dataparsers.nerfstudio_dataparser import NerfstudioDataParserConfig
from nerfstudio.engine.optimizers import AdamOptimizerConfig
from nerfstudio.engine.schedulers import ExponentialDecaySchedulerConfig
from nerfstudio.plugins.types import MethodSpecification

from gs2ci.gs2ci_camera_optimizer import GS2CICameraOptimizerConfig
from gs2ci.gs2ci_model import GS2CIModelConfig
from gs2ci.image_restoration_full_image_datamanager import ImageRestorationFullImageDataManagerConfig
from gs2ci.image_restoration_pipeline import ImageRestorationPipelineConfig
from gs2ci.image_restoration_trainer import ImageRestorationTrainerConfig


gs2ci = MethodSpecification(
    config=ImageRestorationTrainerConfig(
        method_name="gs2ci",
        steps_per_eval_image=500,
        steps_per_eval_batch=500,
        steps_per_save=2000,
        steps_per_eval_all_images=500,
        max_num_iterations=20000,
        mixed_precision=False,
        use_grad_scaler=False,
        gradient_accumulation_steps={"camera_opt": 25},
        pipeline=ImageRestorationPipelineConfig(
            eval_render_start_end=True,
            eval_render_estimated=True,
            datamanager=ImageRestorationFullImageDataManagerConfig(
                dataparser=NerfstudioDataParserConfig(
                    load_3D_points=True,
                    eval_mode="all",
                ),
            ),
            model=GS2CIModelConfig(
                camera_optimizer=GS2CICameraOptimizerConfig(
                    mode="colmap",
                ),
                cull_alpha_thresh=5e-3,
                densify_grad_thresh=4e-4,
                num_downscales=0,
                resolution_schedule=3000,
                background_color="white",
            ),
        ),
        optimizers={
            "means": {
                "optimizer": AdamOptimizerConfig(lr=1.6e-4, eps=1e-15),
                "scheduler": ExponentialDecaySchedulerConfig(
                    lr_final=1.6e-6,
                    max_steps=30000,
                ),
            },
            "features_dc": {
                "optimizer": AdamOptimizerConfig(lr=0.0025, eps=1e-15),
                "scheduler": None,
            },
            "features_rest": {
                "optimizer": AdamOptimizerConfig(lr=0.0025 / 20, eps=1e-15),
                "scheduler": None,
            },
            "opacities": {
                "optimizer": AdamOptimizerConfig(lr=0.05, eps=1e-15),
                "scheduler": None,
            },
            "scales": {
                "optimizer": AdamOptimizerConfig(lr=0.005, eps=1e-15),
                "scheduler": None,
            },
            "quats": {
                "optimizer": AdamOptimizerConfig(lr=0.001, eps=1e-15),
                "scheduler": None
            },
            "camera_opt": {
                "optimizer": AdamOptimizerConfig(lr=1e-2, eps=1e-15),
                "scheduler": ExponentialDecaySchedulerConfig(
                    lr_final=2e-5,
                    max_steps=30000,
                ),
            },
        },
        viewer=ViewerConfig(num_rays_per_chunk=1 << 15),
        vis="viewer",
    ),
    description="Implementation of GS2CI",
)
