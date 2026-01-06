"""
PixelForge - Color Palette Extractor
Extract dominant colors from sprites for consistent styling
"""

import os
from pathlib import Path
from PIL import Image
from collections import Counter
from typing import List, Tuple
import json


def extract_palette(
    image_path: str,
    num_colors: int = 16,
    ignore_transparent: bool = True
) -> List[Tuple[int, int, int]]:
    """
    Extract the most common colors from an image.

    Args:
        image_path: Path to the image
        num_colors: Number of colors to extract
        ignore_transparent: Skip fully transparent pixels

    Returns:
        List of RGB tuples sorted by frequency
    """
    img = Image.open(image_path).convert("RGBA")
    pixels = list(img.getdata())

    # Filter and count colors
    color_counts = Counter()
    for pixel in pixels:
        r, g, b, a = pixel
        if ignore_transparent and a == 0:
            continue
        color_counts[(r, g, b)] += 1

    # Get most common
    palette = [color for color, _ in color_counts.most_common(num_colors)]
    return palette


def palette_to_hex(palette: List[Tuple[int, int, int]]) -> List[str]:
    """Convert RGB palette to hex strings"""
    return [f"#{r:02x}{g:02x}{b:02x}" for r, g, b in palette]


def create_palette_image(
    palette: List[Tuple[int, int, int]],
    swatch_size: int = 32,
    columns: int = 8
) -> Image.Image:
    """Create a visual palette image"""
    import math

    rows = math.ceil(len(palette) / columns)
    width = columns * swatch_size
    height = rows * swatch_size

    img = Image.new("RGB", (width, height), (255, 255, 255))

    for idx, color in enumerate(palette):
        col = idx % columns
        row = idx // columns
        x = col * swatch_size
        y = row * swatch_size

        # Draw swatch
        for px in range(swatch_size):
            for py in range(swatch_size):
                img.putpixel((x + px, y + py), color)

    return img


def analyze_sprite_colors(image_path: str) -> dict:
    """Analyze color statistics of a sprite"""
    img = Image.open(image_path).convert("RGBA")
    pixels = list(img.getdata())

    total_pixels = len(pixels)
    transparent_pixels = sum(1 for p in pixels if p[3] == 0)
    opaque_pixels = total_pixels - transparent_pixels

    # Unique colors
    unique_colors = set()
    for r, g, b, a in pixels:
        if a > 0:
            unique_colors.add((r, g, b))

    return {
        "total_pixels": total_pixels,
        "transparent_pixels": transparent_pixels,
        "opaque_pixels": opaque_pixels,
        "unique_colors": len(unique_colors),
        "transparency_ratio": transparent_pixels / total_pixels if total_pixels > 0 else 0
    }


def batch_extract_palettes(
    input_dir: str,
    output_file: str,
    num_colors: int = 16
) -> dict:
    """Extract palettes from all images in a directory"""
    input_dir = Path(input_dir)
    results = {}

    for img_path in input_dir.glob("*.png"):
        palette = extract_palette(str(img_path), num_colors)
        results[img_path.name] = {
            "palette_rgb": palette,
            "palette_hex": palette_to_hex(palette),
            "stats": analyze_sprite_colors(str(img_path))
        }

    # Save results
    with open(output_file, "w") as f:
        json.dump(results, f, indent=2)

    print(f"Extracted palettes from {len(results)} images")
    return results


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Extract color palettes from sprites")
    parser.add_argument("input", help="Input image or directory")
    parser.add_argument("--colors", "-c", type=int, default=16, help="Number of colors")
    parser.add_argument("--output", "-o", help="Output file for palette")
    parser.add_argument("--visual", "-v", action="store_true", help="Create visual palette")

    args = parser.parse_args()
    input_path = Path(args.input)

    if input_path.is_dir():
        output = args.output or "palettes.json"
        batch_extract_palettes(str(input_path), output, args.colors)
    else:
        palette = extract_palette(str(input_path), args.colors)
        print(f"Palette ({len(palette)} colors):")
        for i, (hex_color, rgb) in enumerate(zip(palette_to_hex(palette), palette)):
            print(f"  {i+1}. {hex_color} - RGB{rgb}")

        if args.visual:
            palette_img = create_palette_image(palette)
            output = args.output or f"{input_path.stem}_palette.png"
            palette_img.save(output)
            print(f"Saved palette image: {output}")


if __name__ == "__main__":
    main()
