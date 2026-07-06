#!/usr/bin/env python3
"""ControlNet OpenPose + IP-Adapter video generation pipeline.

Generates identity-consistent sign language video from:
  - A reference image (identity source via IP-Adapter)
  - A sequence of OpenPose skeleton images (motion via ControlNet)

Key fix: IP-Adapter + fixed seed ensures the same person across all frames.
"""

from __future__ import annotations

import gc
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from PIL import Image


class IdentityPosePipeline:
    """ControlNet OpenPose + IP-Adapter for identity-consistent video generation."""

    def __init__(
        self,
        device: str = "cuda",
        dtype: torch.dtype = torch.float16,
    ):
        self.device = device
        self.dtype = dtype
        self.pipe = None

    def load(self) -> None:
        """Load SD 1.5 + ControlNet OpenPose + IP-Adapter models."""
        print("Loading ControlNet + IP-Adapter models...")

        from diffusers import (
            ControlNetModel,
            StableDiffusionControlNetPipeline,
            DDIMScheduler,
        )

        # Load ControlNet OpenPose
        controlnet = ControlNetModel.from_pretrained(
            "lllyasviel/control_v11p_sd15_openpose",
            torch_dtype=self.dtype,
        )

        # Load SD 1.5 pipeline with ControlNet
        self.pipe = StableDiffusionControlNetPipeline.from_pretrained(
            "runwayml/stable-diffusion-v1-5",
            controlnet=controlnet,
            torch_dtype=self.dtype,
            safety_checker=None,
        )

        # Load IP-Adapter for identity consistency
        self.pipe.load_ip_adapter(
            "h94/IP-Adapter",
            subfolder="models",
            weight_name="ip-adapter-plus_sd15.bin",
        )

        self.pipe.scheduler = DDIMScheduler.from_config(
            self.pipe.scheduler.config,
            beta_schedule="linear",
            clip_sample=False,
            timestep_spacing="linspace",
            steps_offset=1,
        )

        self.pipe.to(self.device)
        self.pipe.enable_vae_slicing()
        self.pipe.enable_model_cpu_offload()

        print("Models loaded successfully.")

    @torch.no_grad()
    def generate_frame(
        self,
        ref_image: Image.Image,
        skeleton_image: Image.Image,
        prompt: str,
        negative_prompt: str = "",
        num_inference_steps: int = 25,
        guidance_scale: float = 7.5,
        controlnet_scale: float = 0.85,
        ip_adapter_scale: float = 0.6,
        seed: int = 42,
    ) -> Image.Image:
        """Generate a single frame with identity + pose control.

        Args:
            ref_image: Reference person image (identity source for IP-Adapter)
            skeleton_image: OpenPose skeleton condition image
        """
        generator = torch.Generator(device=self.device).manual_seed(seed)

        output = self.pipe(
            prompt=prompt,
            negative_prompt=negative_prompt or (
                "blurry, low quality, distorted, deformed, bad anatomy, "
                "different face, different person, multiple faces, extra limbs"
            ),
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            controlnet_conditioning_scale=controlnet_scale,
            ip_adapter_image=ref_image,
            ip_adapter_scale=ip_adapter_scale,
            image=skeleton_image,
            generator=generator,
            width=512,
            height=768,
        )

        return output.images[0]

    def generate(
        self,
        skeleton_images: list[Image.Image],
        ref_image: Image.Image | str | Path,
        output_path: str | Path,
        prompt: str = "",
        negative_prompt: str = "",
        num_inference_steps: int = 25,
        guidance_scale: float = 7.5,
        controlnet_scale: float = 0.85,
        ip_adapter_scale: float = 0.6,
        fps: int = 25,
    ) -> None:
        """Generate identity-consistent video from pose sequence + reference image.

        Args:
            skeleton_images: List of PIL Images (OpenPose skeleton style)
            ref_image: Reference person image (PIL Image or path)
            output_path: Path to save the output .mp4 video
            ip_adapter_scale: IP-Adapter identity strength (0.5-0.8, higher = stronger identity)
        """
        if self.pipe is None:
            self.load()

        # Load reference image
        if isinstance(ref_image, (str, Path)):
            ref_image = Image.open(str(ref_image)).convert("RGB")

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        if not prompt:
            prompt = (
                "a person performing sign language, upper body portrait, "
                "clear hand gestures, high quality, sharp focus, "
                "professional lighting, neutral background, realistic photo"
            )

        total = len(skeleton_images)
        all_frames = []
        base_seed = 42

        for i, skel_img in enumerate(skeleton_images):
            if i % 10 == 0:
                print(f"  Frame {i+1}/{total}...")

            frame = self.generate_frame(
                ref_image=ref_image,
                skeleton_image=skel_img,
                prompt=prompt,
                negative_prompt=negative_prompt,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                controlnet_scale=controlnet_scale,
                ip_adapter_scale=ip_adapter_scale,
                seed=base_seed + i,  # slight variation for natural motion
            )
            all_frames.append(frame)

        print("  Done generating frames.")
        self._save_video(all_frames, output_path, fps)

    def _save_video(
        self,
        frames: list[Image.Image],
        output_path: Path,
        fps: int = 25,
    ) -> None:
        import imageio
        writer = imageio.get_writer(str(output_path), fps=fps, codec="libx264", quality=8)
        for frame in frames:
            writer.append_data(np.array(frame))
        writer.close()
        print(f"Video saved to {output_path}")


def main():
    import argparse
    from mediapipe_to_openpose import poses_to_openpose_images

    p = argparse.ArgumentParser()
    p.add_argument("--pose", type=Path, required=True)
    p.add_argument("--ref", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("outputs/sign_video.mp4"))
    p.add_argument("--prompt", default="")
    p.add_argument("--steps", type=int, default=25)
    p.add_argument("--fps", type=int, default=25)
    p.add_argument("--ip_scale", type=float, default=0.6)
    args = p.parse_args()

    poses = np.load(args.pose).astype(np.float32)
    skel_images = poses_to_openpose_images(poses)

    pipeline = IdentityPosePipeline()
    pipeline.generate(
        skeleton_images=skel_images,
        ref_image=args.ref,
        output_path=args.out,
        prompt=args.prompt,
        ip_adapter_scale=args.ip_scale,
        fps=args.fps,
    )


if __name__ == "__main__":
    main()
