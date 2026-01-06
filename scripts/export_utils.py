"""
PixelForge - Export Utilities
Export sprites in various formats for game engines
"""

import json
from pathlib import Path
from PIL import Image
from typing import Dict, List, Optional, Tuple
import struct


def export_for_unity(
    sprites: List[str],
    output_dir: str,
    atlas_name: str = "sprites"
) -> Dict[str, str]:
    """
    Export sprites with Unity-compatible metadata.

    Creates:
    - sprite_atlas.png - Combined sprite atlas
    - sprite_atlas.json - Unity-compatible sprite metadata
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    images = []
    sprite_data = []

    for sprite_path in sprites:
        img = Image.open(sprite_path).convert("RGBA")
        images.append({
            "image": img,
            "name": Path(sprite_path).stem,
            "width": img.width,
            "height": img.height
        })

    # Create atlas
    max_width = max(i["width"] for i in images)
    total_height = sum(i["height"] for i in images)

    atlas = Image.new("RGBA", (max_width, total_height), (0, 0, 0, 0))

    y_offset = 0
    for item in images:
        atlas.paste(item["image"], (0, y_offset))

        sprite_data.append({
            "name": item["name"],
            "x": 0,
            "y": y_offset,
            "width": item["width"],
            "height": item["height"],
            "pivot": {"x": 0.5, "y": 0.5}
        })

        y_offset += item["height"]

    # Save atlas
    atlas_path = output_dir / f"{atlas_name}.png"
    atlas.save(atlas_path)

    # Save metadata
    metadata = {
        "atlas": f"{atlas_name}.png",
        "width": max_width,
        "height": total_height,
        "sprites": sprite_data
    }

    meta_path = output_dir / f"{atlas_name}.json"
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"Exported Unity atlas: {atlas_path}")
    return {"atlas": str(atlas_path), "metadata": str(meta_path)}


def export_for_godot(
    sprites: List[str],
    output_dir: str,
    resource_name: str = "sprites"
) -> str:
    """
    Export sprites with Godot-compatible .tres resource file.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    tres_content = []
    tres_content.append("[gd_resource type=\"SpriteFrames\" format=2]")
    tres_content.append("")

    # Copy sprites and generate resource
    sprite_refs = []
    for i, sprite_path in enumerate(sprites):
        src = Path(sprite_path)
        dst = output_dir / src.name
        Image.open(src).save(dst)

        sprite_refs.append(f'ExtResource( {i+1} )')
        tres_content.insert(1, f'[ext_resource path="res://sprites/{src.name}" type="Texture" id={i+1}]')

    tres_content.append("[resource]")
    tres_content.append("animations = [ {")
    tres_content.append(f'"frames": [ {", ".join(sprite_refs)} ],')
    tres_content.append('"loop": true,')
    tres_content.append(f'"name": "{resource_name}",')
    tres_content.append('"speed": 5.0')
    tres_content.append("} ]")

    tres_path = output_dir / f"{resource_name}.tres"
    with open(tres_path, "w") as f:
        f.write("\n".join(tres_content))

    print(f"Exported Godot resource: {tres_path}")
    return str(tres_path)


def export_for_gamemaker(
    sprites: List[str],
    output_dir: str,
    sprite_name: str = "spr_sprite"
) -> str:
    """
    Export sprites with GameMaker Studio 2 compatible structure.
    """
    output_dir = Path(output_dir)
    sprite_dir = output_dir / sprite_name
    sprite_dir.mkdir(parents=True, exist_ok=True)

    frames = []
    for i, sprite_path in enumerate(sprites):
        img = Image.open(sprite_path).convert("RGBA")
        frame_path = sprite_dir / f"{i}.png"
        img.save(frame_path)

        frames.append({
            "FrameId": {"name": str(i), "path": f"sprites/{sprite_name}/{sprite_name}.yy"},
            "LayerId": None,
            "resourceVersion": "1.1",
            "name": str(i),
            "tags": [],
            "resourceType": "GMSpriteFrame"
        })

    # Get dimensions from first sprite
    first = Image.open(sprites[0])

    yy_data = {
        "resourceType": "GMSprite",
        "resourceVersion": "1.0",
        "name": sprite_name,
        "width": first.width,
        "height": first.height,
        "frames": frames,
        "sequence": {
            "spriteId": {"name": sprite_name, "path": f"sprites/{sprite_name}/{sprite_name}.yy"},
            "timeUnits": 1,
            "playback": 1,
            "playbackSpeed": 15.0,
            "playbackSpeedType": 0,
            "autoRecord": True,
            "volume": 1.0,
            "length": len(sprites),
            "resourceVersion": "1.4",
            "name": sprite_name,
            "resourceType": "GMSequence"
        }
    }

    yy_path = sprite_dir / f"{sprite_name}.yy"
    with open(yy_path, "w") as f:
        json.dump(yy_data, f, indent=2)

    print(f"Exported GameMaker sprite: {sprite_dir}")
    return str(sprite_dir)


def export_ico(image_path: str, output_path: str, sizes: List[int] = None) -> str:
    """Export sprite as ICO file with multiple sizes"""
    if sizes is None:
        sizes = [16, 32, 48, 64, 128, 256]

    img = Image.open(image_path).convert("RGBA")

    icon_images = []
    for size in sizes:
        resized = img.resize((size, size), Image.NEAREST)
        icon_images.append(resized)

    output_path = Path(output_path)
    icon_images[0].save(
        output_path,
        format="ICO",
        sizes=[(s, s) for s in sizes],
        append_images=icon_images[1:]
    )

    print(f"Exported ICO: {output_path}")
    return str(output_path)


def export_cursor(image_path: str, output_path: str, hotspot: Tuple[int, int] = (0, 0)) -> str:
    """Export sprite as cursor file (.cur)"""
    img = Image.open(image_path).convert("RGBA")

    # Resize to standard cursor size
    if img.size != (32, 32):
        img = img.resize((32, 32), Image.NEAREST)

    output_path = Path(output_path)
    # Save as ICO first (same format, different extension)
    img.save(output_path.with_suffix(".ico"), format="ICO")

    print(f"Exported cursor: {output_path}")
    return str(output_path)


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Export sprites for game engines")
    parser.add_argument("sprites", nargs="+", help="Sprite images to export")
    parser.add_argument("--output", "-o", required=True, help="Output directory")
    parser.add_argument("--format", "-f",
                        choices=["unity", "godot", "gamemaker", "ico"],
                        default="unity", help="Export format")
    parser.add_argument("--name", "-n", default="sprites", help="Resource name")

    args = parser.parse_args()

    if args.format == "unity":
        export_for_unity(args.sprites, args.output, args.name)
    elif args.format == "godot":
        export_for_godot(args.sprites, args.output, args.name)
    elif args.format == "gamemaker":
        export_for_gamemaker(args.sprites, args.output, args.name)
    elif args.format == "ico":
        if len(args.sprites) == 1:
            export_ico(args.sprites[0], f"{args.output}/{args.name}.ico")
        else:
            print("ICO export only supports single image")


if __name__ == "__main__":
    main()
