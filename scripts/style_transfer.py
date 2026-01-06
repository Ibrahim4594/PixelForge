"""
PixelForge - Style Transfer
Apply pixel art style transformations to images
"""

import os
from pathlib import Path
from PIL import Image, ImageFilter, ImageEnhance
import numpy as np
from typing import Tuple, Optional


def reduce_colors(
    image: Image.Image,
    num_colors: int = 16
) -> Image.Image:
    """Reduce image to limited color palette (pixel art style)"""
    # Convert to P mode with limited colors
    return image.convert("P", palette=Image.ADAPTIVE, colors=num_colors).convert("RGBA")


def pixelate(
    image: Image.Image,
    pixel_size: int = 8
) -> Image.Image:
    """Apply pixelation effect"""
    # Downscale then upscale with nearest neighbor
    small = image.resize(
        (image.width // pixel_size, image.height // pixel_size),
        Image.NEAREST
    )
    return small.resize(image.size, Image.NEAREST)


def add_scanlines(
    image: Image.Image,
    opacity: float = 0.3,
    line_width: int = 2
) -> Image.Image:
    """Add retro scanline effect"""
    result = image.convert("RGBA")
    overlay = Image.new("RGBA", result.size, (0, 0, 0, 0))
    pixels = overlay.load()

    for y in range(result.height):
        if (y // line_width) % 2 == 0:
            for x in range(result.width):
                pixels[x, y] = (0, 0, 0, int(255 * opacity))

    return Image.alpha_composite(result, overlay)


def apply_dithering(
    image: Image.Image,
    num_colors: int = 8
) -> Image.Image:
    """Apply Floyd-Steinberg dithering"""
    return image.convert("P", palette=Image.ADAPTIVE, colors=num_colors, dither=Image.FLOYDSTEINBERG).convert("RGBA")


def enhance_contrast(
    image: Image.Image,
    factor: float = 1.5
) -> Image.Image:
    """Enhance contrast for more vibrant pixel art"""
    enhancer = ImageEnhance.Contrast(image)
    return enhancer.enhance(factor)


def enhance_saturation(
    image: Image.Image,
    factor: float = 1.3
) -> Image.Image:
    """Increase color saturation"""
    enhancer = ImageEnhance.Color(image)
    return enhancer.enhance(factor)


def apply_pixel_art_style(
    image: Image.Image,
    target_size: Tuple[int, int] = (64, 64),
    num_colors: int = 16,
    enhance: bool = True
) -> Image.Image:
    """
    Apply full pixel art style transformation.

    Args:
        image: Input image
        target_size: Target resolution for pixel art
        num_colors: Color palette size
        enhance: Apply contrast/saturation enhancement

    Returns:
        Pixel art styled image
    """
    # Resize to target pixel art resolution
    small = image.resize(target_size, Image.LANCZOS)

    # Enhance colors
    if enhance:
        small = enhance_contrast(small, 1.3)
        small = enhance_saturation(small, 1.2)

    # Reduce color palette
    small = reduce_colors(small, num_colors)

    return small


def batch_style_transfer(
    input_dir: str,
    output_dir: str,
    target_size: Tuple[int, int] = (64, 64),
    num_colors: int = 16,
    upscale: int = 4
) -> list:
    """Apply pixel art style to all images in directory"""
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    results = []
    extensions = ["*.png", "*.jpg", "*.jpeg", "*.webp"]

    for ext in extensions:
        for img_path in input_dir.glob(ext):
            try:
                img = Image.open(img_path).convert("RGBA")
                styled = apply_pixel_art_style(img, target_size, num_colors)

                # Upscale for viewing
                if upscale > 1:
                    styled = styled.resize(
                        (styled.width * upscale, styled.height * upscale),
                        Image.NEAREST
                    )

                output_path = output_dir / f"{img_path.stem}_pixel.png"
                styled.save(output_path)
                results.append(str(output_path))

            except Exception as e:
                print(f"Error processing {img_path}: {e}")

    print(f"Processed {len(results)} images")
    return results


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Apply pixel art style to images")
    parser.add_argument("input", help="Input image or directory")
    parser.add_argument("--output", "-o", help="Output path")
    parser.add_argument("--size", "-s", type=int, nargs=2, default=[64, 64], help="Target size")
    parser.add_argument("--colors", "-c", type=int, default=16, help="Color palette size")
    parser.add_argument("--upscale", "-u", type=int, default=4, help="Upscale factor")
    parser.add_argument("--scanlines", action="store_true", help="Add scanline effect")
    parser.add_argument("--dither", action="store_true", help="Apply dithering")

    args = parser.parse_args()
    input_path = Path(args.input)

    if input_path.is_dir():
        output_dir = args.output or str(input_path) + "_pixelated"
        batch_style_transfer(
            str(input_path), output_dir,
            tuple(args.size), args.colors, args.upscale
        )
    else:
        img = Image.open(input_path).convert("RGBA")
        result = apply_pixel_art_style(img, tuple(args.size), args.colors)

        if args.dither:
            result = apply_dithering(result, args.colors)

        if args.upscale > 1:
            result = result.resize(
                (result.width * args.upscale, result.height * args.upscale),
                Image.NEAREST
            )

        if args.scanlines:
            result = add_scanlines(result)

        output_path = args.output or f"{input_path.stem}_pixel.png"
        result.save(output_path)
        print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
