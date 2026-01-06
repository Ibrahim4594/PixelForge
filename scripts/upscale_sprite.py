"""
PixelForge - Pixel Art Upscaler
Upscale sprites while preserving pixel art crispness
"""

import os
from pathlib import Path
from PIL import Image
from typing import Tuple, Optional
import numpy as np


def upscale_nearest(
    image: Image.Image,
    scale: int = 4
) -> Image.Image:
    """
    Upscale using nearest neighbor (preserves pixel art perfectly).
    """
    new_size = (image.width * scale, image.height * scale)
    return image.resize(new_size, Image.NEAREST)


def upscale_with_outline(
    image: Image.Image,
    scale: int = 4,
    outline_color: Tuple[int, int, int] = (0, 0, 0),
    outline_width: int = 1
) -> Image.Image:
    """
    Upscale and add outline to sprites for better visibility.
    """
    # Convert to RGBA
    if image.mode != "RGBA":
        image = image.convert("RGBA")

    # Upscale first
    upscaled = upscale_nearest(image, scale)

    # Create outline
    pixels = np.array(upscaled)
    alpha = pixels[:, :, 3]

    # Find edges (where alpha changes)
    outline_mask = np.zeros_like(alpha, dtype=bool)

    for dx in range(-outline_width, outline_width + 1):
        for dy in range(-outline_width, outline_width + 1):
            if dx == 0 and dy == 0:
                continue
            shifted = np.roll(np.roll(alpha, dx, axis=1), dy, axis=0)
            outline_mask |= (alpha > 0) & (shifted == 0)

    # Apply outline
    result = pixels.copy()
    result[outline_mask] = [*outline_color, 255]

    return Image.fromarray(result)


def upscale_hq(
    image: Image.Image,
    scale: int = 2
) -> Image.Image:
    """
    High-quality upscale using scale2x algorithm for pixel art.
    This preserves pixel art style while smoothing edges.
    """
    if scale not in [2, 4]:
        raise ValueError("HQ upscale only supports 2x or 4x")

    img = image.convert("RGBA")
    pixels = np.array(img)

    def scale2x(src):
        h, w = src.shape[:2]
        dst = np.zeros((h * 2, w * 2, 4), dtype=src.dtype)

        for y in range(h):
            for x in range(w):
                # Get neighbors
                p = src[y, x]
                a = src[max(0, y-1), x]
                b = src[y, min(w-1, x+1)]
                c = src[y, max(0, x-1)]
                d = src[min(h-1, y+1), x]

                # Scale2x algorithm
                if not np.array_equal(c, b) and not np.array_equal(a, d):
                    e0 = a if np.array_equal(c, a) else p
                    e1 = a if np.array_equal(a, b) else p
                    e2 = d if np.array_equal(c, d) else p
                    e3 = d if np.array_equal(b, d) else p
                else:
                    e0 = e1 = e2 = e3 = p

                dst[y*2, x*2] = e0
                dst[y*2, x*2+1] = e1
                dst[y*2+1, x*2] = e2
                dst[y*2+1, x*2+1] = e3

        return dst

    result = pixels
    iterations = 1 if scale == 2 else 2

    for _ in range(iterations):
        result = scale2x(result)

    return Image.fromarray(result)


def batch_upscale(
    input_dir: str,
    output_dir: str,
    scale: int = 4,
    method: str = "nearest"
) -> list:
    """
    Upscale all images in a directory.
    """
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    methods = {
        "nearest": upscale_nearest,
        "outline": upscale_with_outline,
        "hq": upscale_hq,
    }

    if method not in methods:
        raise ValueError(f"Unknown method: {method}. Use: {list(methods.keys())}")

    upscale_func = methods[method]
    results = []

    for img_path in input_dir.glob("*.png"):
        img = Image.open(img_path)

        if method == "hq" and scale not in [2, 4]:
            upscaled = upscale_nearest(img, scale)
        else:
            upscaled = upscale_func(img, scale)

        output_path = output_dir / f"{img_path.stem}_{scale}x.png"
        upscaled.save(output_path)
        results.append(str(output_path))

    print(f"Upscaled {len(results)} images to: {output_dir}")
    return results


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Upscale pixel art sprites")
    parser.add_argument("input", help="Input image or directory")
    parser.add_argument("--output", "-o", help="Output path")
    parser.add_argument("--scale", "-s", type=int, default=4, help="Scale factor")
    parser.add_argument(
        "--method", "-m",
        choices=["nearest", "outline", "hq"],
        default="nearest",
        help="Upscaling method"
    )

    args = parser.parse_args()

    input_path = Path(args.input)

    if input_path.is_dir():
        output_dir = args.output or str(input_path) + "_upscaled"
        batch_upscale(str(input_path), output_dir, args.scale, args.method)
    else:
        img = Image.open(input_path)

        if args.method == "nearest":
            result = upscale_nearest(img, args.scale)
        elif args.method == "outline":
            result = upscale_with_outline(img, args.scale)
        else:
            result = upscale_hq(img, args.scale if args.scale in [2, 4] else 2)

        output_path = args.output or f"{input_path.stem}_{args.scale}x.png"
        result.save(output_path)
        print(f"Saved to: {output_path}")


if __name__ == "__main__":
    main()
