"""
Image restoration trainer.
"""
from __future__ import annotations

import dataclasses
import functools
import os
from typing import Literal, Type
from typing_extensions import assert_never

import torch
from dataclasses import dataclass, field
from nerfstudio.engine.callbacks import TrainingCallbackAttributes
from nerfstudio.engine.trainer import Trainer, TrainerConfig
from nerfstudio.utils import profiler, writer
from nerfstudio.utils.decorators import check_eval_enabled
from nerfstudio.utils.misc import step_check
from nerfstudio.utils.writer import EventName, TimeWriter
from pathlib import Path
import cv2
import numpy as np
import matplotlib.pyplot as plt
from nerfstudio.utils.writer import to8b

from gs2ci.image_restoration_pipeline import ImageRestorationPipeline, ImageRestorationPipelineConfig
from gs2ci.gs2ci_viewer import GS2CIViewer


@dataclass
class ImageRestorationTrainerConfig(TrainerConfig):
    """Configuration for image restoration training"""
    _target: Type = field(default_factory=lambda: ImageRestorationTrainer)
    """The target class to be instantiated."""

    pipeline: ImageRestorationPipelineConfig = field(default_factory=ImageRestorationPipelineConfig)
    """Image restoration pipeline configuration"""

    render_train_trajectories: bool = True
    """Whether to render and save trajectory images for training data after training is complete"""

class ImageRestorationTrainer(Trainer):
    """Image restoration Trainer class"""
    config: ImageRestorationTrainerConfig
    pipeline: ImageRestorationPipeline

    def setup(self, test_mode: Literal["test", "val", "inference"] = "val") -> None:
        """Set up the trainer.

        Args:
            test_mode: The test mode to use.
        """
        # GS2CI: Overriding original setup since we want to use our GS2CIViewer
        self.pipeline = self.config.pipeline.setup(
            device=self.device,
            test_mode=test_mode,
            world_size=self.world_size,
            local_rank=self.local_rank,
            grad_scaler=self.grad_scaler,
        )
        if hasattr(self.pipeline, 'set_base_dir'):
            self.pipeline.set_base_dir(self.base_dir)
        self.optimizers = self.setup_optimizers()

        # set up viewer if enabled
        viewer_log_path = self.base_dir / self.config.viewer.relative_log_filename
        self.viewer_state, banner_messages = None, None
        if self.config.is_viewer_legacy_enabled() and self.local_rank == 0:
            assert_never(self.config.vis)
        if self.config.is_viewer_enabled() and self.local_rank == 0:
            datapath = self.config.data
            if datapath is None:
                datapath = self.base_dir
            self.viewer_state = GS2CIViewer(
                self.config.viewer,
                log_filename=viewer_log_path,
                datapath=datapath,
                pipeline=self.pipeline,
                trainer=self,
                train_lock=self.train_lock,
                share=self.config.viewer.make_share_url,
            )
            banner_messages = self.viewer_state.viewer_info
        self._check_viewer_warnings()

        self._load_checkpoint()

        self.callbacks = self.pipeline.get_training_callbacks(
            TrainingCallbackAttributes(
                optimizers=self.optimizers, grad_scaler=self.grad_scaler, pipeline=self.pipeline, trainer=self
            )
        )

        # set up writers/profilers if enabled
        writer_log_path = self.base_dir / self.config.logging.relative_log_dir
        writer.setup_event_writer(
            self.config.is_wandb_enabled(),
            self.config.is_tensorboard_enabled(),
            self.config.is_comet_enabled(),
            log_dir=writer_log_path,
            experiment_name=self.config.experiment_name,
            project_name=self.config.project_name,
        )
        writer.setup_local_writer(
            self.config.logging, max_iter=self.config.max_num_iterations, banner_messages=banner_messages
        )
        writer.put_config(name="config", config_dict=dataclasses.asdict(self.config), step=0)
        profiler.setup_profiler(self.config.logging, writer_log_path)

        # GS2CI: disable eval if no eval images
        if self.pipeline.datamanager.eval_dataset.cameras is None:
            self.config.steps_per_eval_all_images = int(9e9)
            self.config.steps_per_eval_batch = int(9e9)
            self.config.steps_per_eval_image = int(9e9)

    def _load_checkpoint(self) -> None:
        """Load checkpoint and bind optimizers to the loaded Gaussian parameters.

        Splatfacto resizes ``gauss_params`` by replacing each value in the
        ParameterDict during ``load_state_dict``. If optimizers are created
        before loading, their param groups keep references to the pre-load
        Parameters and resume training becomes a no-op for Gaussians.
        """
        load_dir = self.config.load_dir
        load_checkpoint = self.config.load_checkpoint
        load_path = None

        if load_dir is not None:
            load_step = self.config.load_step
            if load_step is None:
                print("Loading latest Nerfstudio checkpoint from load_dir...")
                load_step = sorted(int(x[x.find("-") + 1 : x.find(".")]) for x in os.listdir(load_dir))[-1]
            load_path = Path(load_dir) / f"step-{load_step:09d}.ckpt"
        elif load_checkpoint is not None:
            load_path = Path(load_checkpoint)

        if load_path is None:
            print("No Nerfstudio checkpoint to load, so training from scratch.")
            return

        assert load_path.exists(), f"Checkpoint {load_path} does not exist"
        loaded_state = torch.load(load_path, map_location="cpu")
        self._start_step = loaded_state["step"] + 1

        self.pipeline.load_pipeline(loaded_state["pipeline"], loaded_state["step"])

        # Rebuild optimizers after loading, because model.load_state_dict can
        # replace Gaussian Parameter objects to match checkpoint point count.
        self.optimizers = self.setup_optimizers()
        self.optimizers.load_optimizers(loaded_state["optimizers"])
        if "schedulers" in loaded_state and self.config.load_scheduler:
            self.optimizers.load_schedulers(loaded_state["schedulers"])
        self.grad_scaler.load_state_dict(loaded_state["scalers"])
        print(f"Done loading Nerfstudio checkpoint from {load_path}")

    @check_eval_enabled
    @profiler.time_function
    def eval_iteration(self, step: int) -> None:
        """Run one iteration with different batch/image/all image evaluations depending on step size.
        Args:
            step: Current training step.
        """
        # a batch of eval rays
        if step_check(step, self.config.steps_per_eval_batch):
            _, eval_loss_dict, eval_metrics_dict = self.pipeline.get_eval_loss_dict(step=step)
            eval_loss = functools.reduce(torch.add, eval_loss_dict.values())
            writer.put_scalar(name="Eval Loss", scalar=eval_loss, step=step)
            writer.put_dict(name="Eval Loss Dict", scalar_dict=eval_loss_dict, step=step)
            writer.put_dict(name="Eval Metrics Dict", scalar_dict=eval_metrics_dict, step=step)
        # one eval image
        if step_check(step, self.config.steps_per_eval_image):
            with TimeWriter(writer, EventName.TEST_RAYS_PER_SEC, write=False) as test_t:
                metrics_dict, images_dict = self.pipeline.get_eval_image_metrics_and_images(step=step)
            writer.put_time(
                name=EventName.TEST_RAYS_PER_SEC,
                duration=metrics_dict["num_rays"] / test_t.duration,
                step=step,
                avg_over_steps=True,
            )
            writer.put_dict(name="Eval Images Metrics", scalar_dict=metrics_dict, step=step)
            group = "Eval Images"
            for image_name, image in images_dict.items():
                writer.put_image(name=group + "/" + image_name, image=image, step=step)

        # all eval images
        if step_check(step, self.config.steps_per_eval_all_images):
            # GS2CI: pass output_path to save rendered images
            metrics_dict = self.pipeline.get_average_eval_image_metrics(step=step, output_path=self.base_dir)
            writer.put_dict(name="Eval Images Metrics Dict (all images)", scalar_dict=metrics_dict, step=step)

    def train(self) -> None:
        """Train the model."""
        if self.config.render_train_trajectories:
            self.render_save_training_trajectories(before_training=True)


        logs_file = self.base_dir / "logs.txt"


        original_train_iteration = self.train_iteration


        def wrapped_train_iteration(step: int):
            loss, loss_dict, metrics_dict = original_train_iteration(step)

            with open(logs_file, 'a') as f:
                f.write(f"[{step},{loss.item():.6f}]\n")
            return loss, loss_dict, metrics_dict


        self.train_iteration = wrapped_train_iteration


        super().train()


    def _train_complete_viewer(self) -> None:
        """Override parent's method to render trajectories before training completes."""
        # Render trajectories if enabled
        if self.config.render_train_trajectories:
            self.render_save_training_trajectories()

        # Then call parent's method
        super()._train_complete_viewer()

    def render_save_training_trajectories(self, before_training: bool = False) -> None:
        """Render and save images from each trajectory in the training set."""

        self.pipeline.eval()

        # Create output directory for trajectory images
        trajectory_dir = self.base_dir / "trajectory_images"
        if before_training:
            trajectory_dir = trajectory_dir / "before_training"
        else:
            trajectory_dir = trajectory_dir / "after_training"
        trajectory_dir.mkdir(parents=True, exist_ok=True)


        all_trajectories = {}

        # Use train_dataset instead of train_dataloader
        train_dataset = self.pipeline.datamanager.train_dataset
        if train_dataset is None:
            print("Warning: No training dataset available for rendering trajectories.")
            return

        # Create indices for the training dataset
        indices = list(range(len(train_dataset)))
        total_images = len(indices)
        print(f"Starting to render trajectory images for {total_images} training images...")

        # Iterate through all training images
        for idx in indices:
            print(f"Processing image {idx+1}/{total_images}")

            # Create the camera
            camera = train_dataset.cameras[idx:idx+1].to(self.device)
            virtual_cameras = self.pipeline.model.camera_optimizer.apply_to_camera(camera, "uniform")
            image_idx = idx

            # Create subdirectory for this image's trajectory
            img_trajectory_dir = trajectory_dir / f"image_{image_idx:04d}"
            img_trajectory_dir.mkdir(exist_ok=True)

            # We need to directly access the model to get the raw virtual views
            # First, make sure the camera has the correct metadata
            # Add cam_idx to metadata if not already present
            if camera.metadata is None:
                camera.metadata = {"cam_idx": idx}
            elif "cam_idx" not in camera.metadata:
                camera.metadata["cam_idx"] = idx

            camera_poses = [cam.camera_to_worlds for cam in virtual_cameras]


            num_base = self.pipeline.model.config.num_base_cameras
            if len(camera_poses) > num_base:
                camera_poses = camera_poses[:num_base]
                virtual_cameras = virtual_cameras[:num_base]

            if len(camera_poses) >= 2:

                def to_homogeneous(pose):

                    if pose.dim() > 2:
                        pose = pose.squeeze()
                    if pose.shape[-1] == 4 and pose.shape[-2] == 4:
                        return pose
                    homogeneous = torch.eye(4, device=pose.device)
                    homogeneous[:3, :4] = pose
                    return homogeneous



                pose0_homo = to_homogeneous(camera_poses[0])
                pose1_homo = to_homogeneous(camera_poses[1])
                transform_1_to_0 = torch.matmul(pose0_homo, torch.inverse(pose1_homo))


                penultimate_pose = to_homogeneous(camera_poses[-2])
                last_pose = to_homogeneous(camera_poses[-1])
                transform_to_last = torch.matmul(last_pose, torch.inverse(penultimate_pose))


                extrapolated_pose_0 = torch.matmul(transform_1_to_0, pose0_homo)
                extrapolated_pose_last = torch.matmul(transform_to_last, last_pose)



                interpolation_poses = []
                for j in range(len(camera_poses)-1):
                    pose1 = to_homogeneous(camera_poses[j])
                    pose2 = to_homogeneous(camera_poses[j+1])


                    R1 = pose1[:3, :3]
                    t1 = pose1[:3, 3]
                    R2 = pose2[:3, :3]
                    t2 = pose2[:3, 3]


                    t_interp = 0.5 * (t1 + t2)



                    R_rel = torch.matmul(R2, R1.T if R1.dim() == 2 else R1.mT)



                    trace = R_rel[0, 0] + R_rel[1, 1] + R_rel[2, 2]
                    theta = torch.acos(torch.clamp((trace - 1) / 2, -1.0, 1.0))

                    if theta.abs() < 1e-6:

                        R_interp = R1
                    else:


                        w = torch.stack([
                            R_rel[2, 1] - R_rel[1, 2],
                            R_rel[0, 2] - R_rel[2, 0],
                            R_rel[1, 0] - R_rel[0, 1]
                        ]) / (2 * torch.sin(theta))


                        theta_interp = 0.5 * theta


                        K = torch.zeros(3, 3, device=w.device)
                        K[0, 1] = -w[2]
                        K[0, 2] = w[1]
                        K[1, 0] = w[2]
                        K[1, 2] = -w[0]
                        K[2, 0] = -w[1]
                        K[2, 1] = w[0]

                        R_rel_interp = torch.eye(3, device=w.device) + \
                                       torch.sin(theta_interp) * K + \
                                       (1 - torch.cos(theta_interp)) * torch.matmul(K, K)


                        R_interp = torch.matmul(R_rel_interp, R1)


                    interp_pose = torch.eye(4, device=pose1.device)
                    interp_pose[:3, :3] = R_interp
                    interp_pose[:3, 3] = t_interp

                    interpolation_poses.append(interp_pose)


                from nerfstudio.cameras.cameras import Cameras

                def _cam_from_pose(pose, ref_cam):
                    return Cameras(
                        camera_to_worlds=pose,
                        fx=ref_cam.fx, fy=ref_cam.fy,
                        cx=ref_cam.cx, cy=ref_cam.cy,
                        width=ref_cam.width, height=ref_cam.height,
                        distortion_params=ref_cam.distortion_params,
                        camera_type=ref_cam.camera_type,
                        times=ref_cam.times, metadata=ref_cam.metadata,
                    )

                augmented_virtual_cameras = []


                augmented_virtual_cameras.append(_cam_from_pose(extrapolated_pose_0, virtual_cameras[0]))


                for j in range(len(virtual_cameras)):
                    augmented_virtual_cameras.append(virtual_cameras[j])
                    if j < len(interpolation_poses):
                        cam1, cam2 = virtual_cameras[j], virtual_cameras[j + 1]
                        t = 0.5
                        interp_camera = Cameras(
                            camera_to_worlds=interpolation_poses[j],
                            fx=(1 - t) * cam1.fx + t * cam2.fx,
                            fy=(1 - t) * cam1.fy + t * cam2.fy,
                            cx=(1 - t) * cam1.cx + t * cam2.cx,
                            cy=(1 - t) * cam1.cy + t * cam2.cy,
                            width=cam1.width, height=cam1.height,
                            distortion_params=cam1.distortion_params,
                            camera_type=cam1.camera_type,
                            times=cam1.times, metadata=cam1.metadata,
                        )
                        augmented_virtual_cameras.append(interp_camera)


                augmented_virtual_cameras.append(
                    _cam_from_pose(extrapolated_pose_last, virtual_cameras[-1])
                )

                virtual_cameras = augmented_virtual_cameras


            trajectory_points = []
            for vcam in virtual_cameras:


                cam_position = vcam.camera_to_worlds[0, :3, 3].detach().cpu().numpy()
                trajectory_points.append(cam_position)


            all_trajectories[image_idx] = {
                'points': np.array(trajectory_points),
                'color': np.random.rand(3),
            }


            np.save(f"{img_trajectory_dir}/trajectory_points.npy", np.array(trajectory_points))

            # Render each virtual camera view separately to get individual frames
            num_base = self.pipeline.model.config.num_base_cameras
            rendered_images = []
            with torch.no_grad():
                for i, vcam in enumerate(virtual_cameras):
                    outputs = self.pipeline.model.get_outputs_for_camera(vcam, mode="rendering")
                    rgb = outputs.get("rgb", None)
                    if rgb is not None:
                        rgb = rgb.squeeze(0)
                        rgb_np = to8b(rgb.detach().cpu()).numpy()
                        rendered_images.append(rgb_np)

                        filename = f"{img_trajectory_dir}/frame_{i:03d}.png"
                        cv2.imwrite(filename, cv2.cvtColor(rgb_np, cv2.COLOR_RGB2BGR))


            if len(rendered_images) == 1 + 2 * num_base:


                base_dir = img_trajectory_dir / "base_views"
                base_dir.mkdir(exist_ok=True)
                for j in range(num_base):
                    src_idx = 1 + 2 * j
                    cv2.imwrite(str(base_dir / f"{j:03d}.png"),
                                cv2.cvtColor(rendered_images[src_idx], cv2.COLOR_RGB2BGR))


                all_dir = img_trajectory_dir / "all_views"
                all_dir.mkdir(exist_ok=True)
                for j, img in enumerate(rendered_images):
                    cv2.imwrite(str(all_dir / f"{j:03d}.png"),
                                cv2.cvtColor(img, cv2.COLOR_RGB2BGR))

                print(f"  Saved {num_base} base views to {base_dir}")
                print(f"  Saved {len(rendered_images)} interleaved views to {all_dir}")

            print(f"Completed processing image {idx+1}/{total_images}")

        print("Finished processing all images")


        self._plot_all_trajectories(all_trajectories, trajectory_dir)

        print(f"Trajectory images saved to {trajectory_dir}")


        self.pipeline.train()

    def _plot_all_trajectories(self, trajectories, output_dir):
        """Plot all camera trajectories and save 3D and planar projections.

        Args:
            trajectories: Mapping from image index to trajectory points and color.
            output_dir: Directory for trajectory plots.
        """
        if not trajectories:
            print("Warning: No trajectories to plot")
            return


        fig = plt.figure(figsize=(12, 10))
        ax = fig.add_subplot(111, projection='3d')


        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        ax.set_title('Camera Trajectories')


        all_points = np.vstack([traj['points'] for traj in trajectories.values()])
        min_vals = np.min(all_points, axis=0)
        max_vals = np.max(all_points, axis=0)


        range_vals = max_vals - min_vals
        min_vals -= range_vals * 0.1
        max_vals += range_vals * 0.1


        ax.set_xlim([min_vals[0], max_vals[0]])
        ax.set_ylim([min_vals[1], max_vals[1]])
        ax.set_zlim([min_vals[2], max_vals[2]])


        for img_idx, traj_data in trajectories.items():
            points = traj_data['points']
            color = traj_data['color']


            ax.plot(points[:, 0], points[:, 1], points[:, 2], '-', color=color, linewidth=2,
                    label=f'Image {img_idx}')


            ax.scatter(points[0, 0], points[0, 1], points[0, 2], color=color, s=50, marker='o')


            ax.scatter(points[-1, 0], points[-1, 1], points[-1, 2], color=color, s=50, marker='x')


        ax.legend()


        ax.view_init(elev=30, azim=45)


        trajectories_plot_path = output_dir / "all_trajectories_3d.png"
        plt.savefig(trajectories_plot_path, dpi=300, bbox_inches='tight')
        print(f"Saved 3D trajectories plot to {trajectories_plot_path}")


        for i, angle in enumerate([0, 90, 180, 270]):
            ax.view_init(elev=30, azim=angle)
            angle_path = output_dir / f"all_trajectories_3d_angle_{angle}.png"
            plt.savefig(angle_path, dpi=300, bbox_inches='tight')

        plt.close(fig)


        projections = [
            ('XY', [0, 1], 'Z'),
            ('XZ', [0, 2], 'Y'),
            ('YZ', [1, 2], 'X')
        ]

        for proj_name, axes, perp_axis in projections:
            fig, ax = plt.subplots(figsize=(10, 8))

            for img_idx, traj_data in trajectories.items():
                points = traj_data['points']
                color = traj_data['color']


                ax.plot(points[:, axes[0]], points[:, axes[1]], '-', color=color, linewidth=2,
                        label=f'Image {img_idx}')


                ax.scatter(points[0, axes[0]], points[0, axes[1]], color=color, s=50, marker='o')


                ax.scatter(points[-1, axes[0]], points[-1, axes[1]], color=color, s=50, marker='x')


            ax.set_xlabel(f"{proj_name[0]}")
            ax.set_ylabel(f"{proj_name[1]}")
            ax.set_title(f"{proj_name} Projection of Camera Trajectories")


            ax.legend()


            ax.set_aspect('equal')


            proj_path = output_dir / f"all_trajectories_{proj_name}.png"
            plt.savefig(proj_path, dpi=300, bbox_inches='tight')
            print(f"Saved {proj_name} projection to {proj_path}")

            plt.close(fig)

    def render_save_training_trajectories_with_points(self) -> None:
        """Render and save images from each trajectory in the training set."""
        self.pipeline.eval()
