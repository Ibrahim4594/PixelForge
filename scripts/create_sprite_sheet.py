"""
PixelForge - Sprite Sheet Creator
Combine multiple sprites into a sprite sheet
"""

import os
from pathlib import Path
from PIL import Image
import math
from typing import List, Tuple, Optional


def create_sprite_sheet(
    image_paths: List[str],
    output_path: str,
    columns: int = 4,
    sprite_size: Optional[Tuple[int, int]] = None,
    padding: int = 2,
    background_color: Tuple[int, int, int, int] = (0, 0, 0, 0),
) -> Image.Image:
    """
    Create a sprite sheet from multiple images.

    Args:
        image_paths: List of paths to sprite images
        output_path: Where to save the sprite sheet
        columns: Number of columns in the sheet
        sprite_size: Size to resize each sprite (width, height). None = keep original
        padding: Pixels between sprites
        background_color: RGBA background color

    Returns:
        The combined sprite sheet image
    """

    if not image_paths:
        raise ValueError("No images provided")

    # Load all images
    images = []
    for path in image_paths:
        img = Image.open(path).convert("RGBA")
        if sprite_size:
            img = img.resize(sprite_size, Image.NEAREST)
        images.append(img)

    # Get sprite dimensions
    sprite_width = max(img.width for img in images)
    sprite_height = max(img.height for img in images)

    # Calculate sheet dimensions
    rows = math.ceil(len(images) / columns)
    sheet_width = columns * sprite_width + (columns + 1) * padding
    sheet_height = rows * sprite_height + (rows + 1) * padding

    # Create sprite sheet
    sprite_sheet = Image.new("RGBA", (sheet_width, sheet_height), background_color)

    # Place sprites
    for idx, img in enumerate(images):
        col = idx % columns
        row = idx // columns

        x = padding + col * (sprite_width + padding)
        y = padding + row * (sprite_height + padding)

        # Center sprite in cell if smaller
        offset_x = (sprite_width - img.width) // 2
        offset_y = (sprite_height - img.height) // 2

        sprite_sheet.paste(img, (x + offset_x, y + offset_y), img)

    # Save sprite sheet
    sprite_sheet.save(output_path)
    print(f"Sprite sheet saved to: {output_path}")
    print(f"  - Dimensions: {sheet_width}x{sheet_height}")
    print(f"  - Grid: {columns}x{rows}")
    print(f"  - Total sprites: {len(images)}")

    return sprite_sheet


def split_sprite_sheet(
    sheet_path: str,
    output_dir: str,
    columns: int,
    rows: int,
    sprite_size: Tuple[int, int],
    prefix: str = "sprite",
) -> List[str]:
    """
    Split a sprite sheet into individual sprites.

    Args:
        sheet_path: Path to sprite sheet
        output_dir: Directory to save individual sprites
        columns: Number of columns in sheet
        rows: Number of rows in sheet
        sprite_size: Size of each sprite (width, height)
        prefix: Filename prefix for output sprites

    Returns:
        List of output file paths
    """

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    sheet = Image.open(sheet_path)
    sprite_width, sprite_height = sprite_size

    output_paths = []
    idx = 0

    for row in range(rows):
        for col in range(columns):
            x = col * sprite_width
            y = row * sprite_height

            # Crop sprite
            sprite = sheet.crop((x, y, x + sprite_width, y + sprite_height))

            # Check if sprite is not empty
            if sprite.getbbox():
                output_path = output_dir / f"{prefix}_{idx:04d}.png"
                sprite.save(output_path)
                output_paths.append(str(output_path))
                idx += 1

    print(f"Extracted {len(output_paths)} sprites to: {output_dir}")
    return output_paths


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Create or split sprite sheets")
    subparsers = parser.add_subparsers(dest="command")

    # Create command
    create_parser = subparsers.add_parser("create", help="Create sprite sheet")
    create_parser.add_argument("images", nargs="+", help="Input images")
    create_parser.add_argument("--output", "-o", required=True, help="Output path")
    create_parser.add_argument("--columns", "-c", type=int, default=4)
    create_parser.add_argument("--size", "-s", type=int, nargs=2, help="Sprite size")
    create_parser.add_argument("--padding", "-p", type=int, default=2)

    # Split command
    split_parser = subparsers.add_parser("split", help="Split sprite sheet")
    split_parser.add_argument("sheet", help="Input sprite sheet")
    split_parser.add_argument("--output", "-o", required=True, help="Output directory")
    split_parser.add_argument("--columns", "-c", type=int, required=True)
    split_parser.add_argument("--rows", "-r", type=int, required=True)
    split_parser.add_argument("--size", "-s", type=int, nargs=2, required=True)

    args = parser.parse_args()

    if args.command == "create":
        create_sprite_sheet(
            image_paths=args.images,
            output_path=args.output,
            columns=args.columns,
            sprite_size=tuple(args.size) if args.size else None,
            padding=args.padding,
        )
    elif args.command == "split":
        split_sprite_sheet(
            sheet_path=args.sheet,
            output_dir=args.output,
            columns=args.columns,
            rows=args.rows,
            sprite_size=tuple(args.size),
        )
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
