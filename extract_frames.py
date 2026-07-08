import os, sys
from pathlib import Path
import numpy as np
from PIL import Image

video_path = r"C:\Users\郝星然\Downloads\sign_video (1).mp4"
out_dir = r"C:\Users\郝星然\Downloads\video_frames"
os.makedirs(out_dir, exist_ok=True)

import imageio
reader = imageio.get_reader(video_path)
total = reader.count_frames()
meta = reader.get_meta_data()
print(f"Total frames: {total}")
print(f"FPS: {meta.get('fps', '?')}")
print(f"Duration: {total / meta.get('fps', 25):.1f}s")

# Extract key frames
positions = [0, total//4, total//2, 3*total//4, total-1]
for i, pos in enumerate(positions):
    frame = reader.get_data(pos)
    img = Image.fromarray(frame)
    path = os.path.join(out_dir, f"frame_{i:02d}.png")
    img.save(path)
    print(f"Frame {i}: pos={pos} saved")

reader.close()
print(f"\nFrames saved to: {out_dir}")