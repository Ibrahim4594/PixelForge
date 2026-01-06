"""
PixelForge - Animation Utilities
Tools for creating and managing sprite animations
"""

import os
from pathlib import Path
from PIL import Image, ImageDraw
from typing import List, Tuple, Optional
import json


def create_animation_frames(
    base_sprite: Image.Image,
    num_frames: int = 4,
    animation_type: str = "idle"
) -> List[Image.Image]:
    """
    Create simple animation frames from a base sprite.

    Args:
        base_sprite: The base sprite image
        num_frames: Number of frames to generate
        animation_type: Type of animation (idle, walk, bounce)

    Returns:
        List of animation frame images
    """
    frames = []
    width, height = base_sprite.size

    if animation_type == "idle":
        # Subtle breathing/floating effect
        offsets = [0, -1, -2, -1, 0, 1, 2, 1]
        for i in range(num_frames):
            offset = offsets[i % len(offsets)]
            frame = Image.new("RGBA", (width, height + 4), (0, 0, 0, 0))
            frame.paste(base_sprite, (0, 2 + offset), base_sprite if base_sprite.mode == "RGBA" else None)
            frames.append(frame)

    elif animation_type == "bounce":
        # Bouncing effect
        import math
        for i in range(num_frames):
            t = i / num_frames
            offset = int(abs(math.sin(t * math.pi * 2)) * 4)
            frame = Image.new("RGBA", (width, height + 4), (0, 0, 0, 0))
            frame.paste(base_sprite, (0, 4 - offset), base_sprite if base_sprite.mode == "RGBA" else None)
            frames.append(frame)

    elif animation_type == "walk":
        # Simple walk cycle (left-right lean)
        leans = [0, 1, 0, -1]
        for i in range(num_frames):
            lean = leans[i % len(leans)]
            frame = Image.new("RGBA", (width + 2, height), (0, 0, 0, 0))
            frame.paste(base_sprite, (1 + lean, 0), base_sprite if base_sprite.mode == "RGBA" else None)
            frames.append(frame)
    else:
        # Default: just duplicate
        frames = [base_sprite.copy() for _ in range(num_frames)]

    return frames


def save_animation_gif(
    frames: List[Image.Image],
    output_path: str,
    duration: int = 100,
    loop: int = 0
):
    """
    Save frames as an animated GIF.

    Args:
        frames: List of PIL Images
        output_path: Where to save the GIF
        duration: Duration per frame in milliseconds
        loop: Number of loops (0 = infinite)
    """
    if not frames:
        raise ValueError("No frames to save")

    # Convert to palette mode for GIF
    palette_frames = []
    for frame in frames:
        if frame.mode == "RGBA":
            # Create a white background
            bg = Image.new("RGBA", frame.size, (255, 255, 255, 255))
            bg.paste(frame, mask=frame.split()[3])
            palette_frames.append(bg.convert("P", palette=Image.ADAPTIVE))
        else:
            palette_frames.append(frame.convert("P", palette=Image.ADAPTIVE))

    palette_frames[0].save(
        output_path,
        save_all=True,
        append_images=palette_frames[1:],
        duration=duration,
        loop=loop,
        optimize=False
    )
    print(f"Saved animation: {output_path}")


def create_animation_strip(
    frames: List[Image.Image],
    horizontal: bool = True
) -> Image.Image:
    """Create a sprite strip from animation frames"""
    if not frames:
        raise ValueError("No frames provided")

    frame_width = max(f.width for f in frames)
    frame_height = max(f.height for f in frames)

    if horizontal:
        strip = Image.new("RGBA", (frame_width * len(frames), frame_height), (0, 0, 0, 0))
        for i, frame in enumerate(frames):
            strip.paste(frame, (i * frame_width, 0), frame if frame.mode == "RGBA" else None)
    else:
        strip = Image.new("RGBA", (frame_width, frame_height * len(frames)), (0, 0, 0, 0))
        for i, frame in enumerate(frames):
            strip.paste(frame, (0, i * frame_height), frame if frame.mode == "RGBA" else None)

    return strip


def load_animation_strip(
    strip_path: str,
    frame_width: int,
    frame_height: int,
    horizontal: bool = True
) -> List[Image.Image]:
    """Load frames from a sprite strip"""
    strip = Image.open(strip_path)
    frames = []

    if horizontal:
        num_frames = strip.width // frame_width
        for i in range(num_frames):
            frame = strip.crop((
                i * frame_width, 0,
                (i + 1) * frame_width, frame_height
            ))
            frames.append(frame)
    else:
        num_frames = strip.height // frame_height
        for i in range(num_frames):
            frame = strip.crop((
                0, i * frame_height,
                frame_width, (i + 1) * frame_height
            ))
            frames.append(frame)

    return frames


def create_animation_metadata(
    name: str,
    frames: List[str],
    frame_duration: int = 100,
    loop: bool = True
) -> dict:
    """Create animation metadata for game engines"""
    return {
        "name": name,
        "frames": frames,
        "frame_duration_ms": frame_duration,
        "total_duration_ms": frame_duration * len(frames),
        "loop": loop,
        "frame_count": len(frames)
    }


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Animation utilities for sprites")
    parser.add_argument("input", help="Input sprite image")
    parser.add_argument("--type", "-t", choices=["idle", "walk", "bounce"], default="idle")
    parser.add_argument("--frames", "-f", type=int, default=4, help="Number of frames")
    parser.add_argument("--output", "-o", help="Output path")
    parser.add_argument("--gif", action="store_true", help="Save as GIF")
    parser.add_argument("--duration", "-d", type=int, default=100, help="Frame duration (ms)")

    args = parser.parse_args()

    sprite = Image.open(args.input)
    frames = create_animation_frames(sprite, args.frames, args.type)

    output_base = args.output or f"{Path(args.input).stem}_{args.type}"

    if args.gif:
        save_animation_gif(frames, f"{output_base}.gif", args.duration)
    else:
        strip = create_animation_strip(frames)
        strip.save(f"{output_base}_strip.png")
        print(f"Saved strip: {output_base}_strip.png")


if __name__ == "__main__":
    main()
