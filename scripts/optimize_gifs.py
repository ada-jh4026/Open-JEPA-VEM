"""Compress selected full-length clips from an extracted release_artifacts directory."""
from pathlib import Path
from PIL import Image, ImageSequence
import argparse

def optimize(source, dest):
    with Image.open(source) as im:
        for width, colors in [(1048,96),(960,64),(840,48),(720,32)]:
            im.seek(0)
            frames, delays = [], []
            for frame in ImageSequence.Iterator(im):
                delays.append(frame.info.get("duration", 80))
                rgb = frame.convert("RGB")
                rgb.thumbnail((width, 500), Image.Resampling.LANCZOS)
                frames.append(rgb.quantize(colors, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE))
            frames[0].save(dest, save_all=True, append_images=frames[1:], duration=delays, loop=0, optimize=True)
            if dest.stat().st_size < 8_000_000:
                print(dest, dest.stat().st_size)
                return
    raise ValueError("GIF exceeded size budget")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--out", type=Path, default=Path("assets/gifs"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for name in ("occlusion_blackout","object_slip_reset"):
        optimize(args.source / "dynamic_pomdp/gifs" / f"dynamic_{name}_task9.gif", args.out / f"{name}.gif")
    optimize(args.source / "gifs/pomdp_compare_libero_10_task9.gif", args.out / "clean.gif")
