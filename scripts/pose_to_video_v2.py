#!/usr/bin/env python3
"""Simplified pose-to-video: ControlNet OpenPose only, no IP-Adapter.

Directly uses ControlNet OpenPose conditioning with a descriptive text prompt
for appearance. No reference image needed — appearance comes from the prompt.
"""

from __future__ import annotations

import gc, argparse
from pathlib import Path
import numpy as np
import torch
from PIL import Image


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--pose", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("outputs/sign_video.mp4"))
    p.add_argument("--prompt", default="a person performing sign language, upper body, front view, realistic, high quality")
    p.add_argument("--negative", default="blurry, distorted, bad anatomy, extra limbs, missing limbs, deformed hands, multiple people")
    p.add_argument("--steps", type=int, default=25)
    p.add_argument("--guidance", type=float, default=7.5)
    p.add_argument("--control_scale", type=float, default=0.95)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--fps", type=int, default=12)
    return p.parse_args()


def main():
    args = parse_args()
    from mediapipe_to_openpose import poses_to_openpose_images

    # Load poses
    poses = np.load(args.pose).astype(np.float32)
    print(f"Loaded {poses.shape[0]} frames")

    # Convert to skeleton images
    skel_images = poses_to_openpose_images(poses, canvas_size=(512, 768))
    print(f"Generated {len(skel_images)} skeleton frames")

    # Load ControlNet only pipeline
    from diffusers import ControlNetModel, StableDiffusionControlNetPipeline, DDIMScheduler
    print("Loading ControlNet...")
    controlnet = ControlNetModel.from_pretrained(
        "lllyasviel/control_v11p_sd15_openpose", torch_dtype=torch.float16
    )
    pipe = StableDiffusionControlNetPipeline.from_pretrained(
        "runwayml/stable-diffusion-v1-5",
        controlnet=controlnet,
        torch_dtype=torch.float16,
        safety_checker=None,
    )
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    pipe.to("cuda")
    pipe.enable_vae_slicing()
    print("Loaded.")

    # Generate frames — ALL with same seed for consistency
    all_frames = []
    generator = torch.Generator(device="cuda").manual_seed(args.seed)

    for i, skel in enumerate(skel_images):
        if i % 10 == 0:
            print(f"  Frame {i+1}/{len(skel_images)}...")

        result = pipe(
            prompt=args.prompt,
            negative_prompt=args.negative,
            image=skel,
            num_inference_steps=args.steps,
            guidance_scale=args.guidance,
            controlnet_conditioning_scale=args.control_scale,
            generator=generator,
            width=512,
            height=768,
        )
        all_frames.append(result.images[0])

    # Save video
    import imageio
    args.out.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(str(args.out), fps=args.fps, codec="libx264", quality=8)
    for f in all_frames:
        writer.append_data(np.array(f))
    writer.close()
    print(f"Saved to {args.out}")


if __name__ == "__main__":
    main()
