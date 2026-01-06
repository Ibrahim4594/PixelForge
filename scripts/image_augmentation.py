"""
PixelForge - Image Augmentation
Data augmentation specifically designed for pixel art
"""

import random
from PIL import Image, ImageEnhance, ImageOps
import numpy as np
from pathlib import Path
from typing import List, Tuple, Callable


def flip_horizontal(image: Image.Image) -> Image.Image:
    """Flip image horizontally"""
    return ImageOps.mirror(image)


def flip_vertical(image: Image.Image) -> Image.Image:
    """Flip image vertically"""
    return ImageOps.flip(image)


def rotate_90(image: Image.Image) -> Image.Image:
    """Rotate 90 degrees clockwise"""
    return image.rotate(-90, expand=True)


def rotate_180(image: Image.Image) -> Image.Image:
    """Rotate 180 degrees"""
    return image.rotate(180)


def rotate_270(image: Image.Image) -> Image.Image:
    """Rotate 270 degrees (90 counter-clockwise)"""
    return image.rotate(-270, expand=True)


def shift_hue(image: Image.Image, amount: int = 30) -> Image.Image:
    """Shift hue by specified amount"""
    if image.mode != "RGBA":
        image = image.convert("RGBA")

    # Convert to HSV
    hsv = image.convert("HSV")
    h, s, v = hsv.split()

    # Shift hue
    h_array = np.array(h)
    h_shifted = (h_array.astype(int) + amount) % 256
    h_new = Image.fromarray(h_shifted.astype(np.uint8), mode="L")

    # Merge back
    hsv_new = Image.merge("HSV", (h_new, s, v))
    rgb_new = hsv_new.convert("RGB")

    # Preserve alpha
    if image.mode == "RGBA":
        r, g, b = rgb_new.split()
        return Image.merge("RGBA", (r, g, b, image.split()[3]))

    return rgb_new


def adjust_brightness(image: Image.Image, factor: float = 1.2) -> Image.Image:
    """Adjust brightness"""
    enhancer = ImageEnhance.Brightness(image)
    return enhancer.enhance(factor)


def adjust_contrast(image: Image.Image, factor: float = 1.2) -> Image.Image:
    """Adjust contrast"""
    enhancer = ImageEnhance.Contrast(image)
    return enhancer.enhance(factor)


def adjust_saturation(image: Image.Image, factor: float = 1.2) -> Image.Image:
    """Adjust color saturation"""
    enhancer = ImageEnhance.Color(image)
    return enhancer.enhance(factor)


def add_noise(image: Image.Image, intensity: float = 0.1) -> Image.Image:
    """Add slight noise (use sparingly for pixel art)"""
    img_array = np.array(image)

    # Only add noise to non-transparent pixels
    if image.mode == "RGBA":
        mask = img_array[:, :, 3] > 0
        noise = np.random.randint(-int(255 * intensity), int(255 * intensity) + 1,
                                   img_array[:, :, :3].shape)
        img_array[:, :, :3] = np.clip(
            img_array[:, :, :3].astype(int) + noise * mask[:, :, np.newaxis],
            0, 255
        ).astype(np.uint8)
    else:
        noise = np.random.randint(-int(255 * intensity), int(255 * intensity) + 1,
                                   img_array.shape)
        img_array = np.clip(img_array.astype(int) + noise, 0, 255).astype(np.uint8)

    return Image.fromarray(img_array)


def create_silhouette(image: Image.Image, color: Tuple[int, int, int] = (0, 0, 0)) -> Image.Image:
    """Create solid color silhouette"""
    if image.mode != "RGBA":
        image = image.convert("RGBA")

    pixels = np.array(image)
    mask = pixels[:, :, 3] > 0

    result = np.zeros_like(pixels)
    result[mask] = [*color, 255]

    return Image.fromarray(result)


def apply_random_augmentation(
    image: Image.Image,
    augmentations: List[str] = None
) -> Tuple[Image.Image, str]:
    """Apply a random augmentation and return the augmented image with the name"""
    if augmentations is None:
        augmentations = ["flip_h", "flip_v", "hue", "brightness", "contrast"]

    aug_funcs = {
        "flip_h": flip_horizontal,
        "flip_v": flip_vertical,
        "rotate_90": rotate_90,
        "rotate_180": rotate_180,
        "hue": lambda img: shift_hue(img, random.randint(20, 60)),
        "brightness": lambda img: adjust_brightness(img, random.uniform(0.8, 1.2)),
        "contrast": lambda img: adjust_contrast(img, random.uniform(0.9, 1.3)),
        "saturation": lambda img: adjust_saturation(img, random.uniform(0.8, 1.3)),
    }

    aug_name = random.choice(augmentations)
    if aug_name in aug_funcs:
        return aug_funcs[aug_name](image), aug_name

    return image, "none"


def augment_dataset(
    input_dir: str,
    output_dir: str,
    augmentations_per_image: int = 3
) -> List[str]:
    """Augment all images in a directory"""
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    results = []

    for img_path in input_dir.glob("*.png"):
        img = Image.open(img_path)

        # Save original
        orig_path = output_dir / f"{img_path.stem}_orig.png"
        img.save(orig_path)
        results.append(str(orig_path))

        # Generate augmentations
        for i in range(augmentations_per_image):
            aug_img, aug_name = apply_random_augmentation(img)
            aug_path = output_dir / f"{img_path.stem}_{aug_name}_{i}.png"
            aug_img.save(aug_path)
            results.append(str(aug_path))

    print(f"Generated {len(results)} images ({len(results) - len(list(input_dir.glob('*.png')))} augmented)")
    return results


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Augment pixel art dataset")
    parser.add_argument("input", help="Input image or directory")
    parser.add_argument("--output", "-o", help="Output directory")
    parser.add_argument("--count", "-n", type=int, default=3, help="Augmentations per image")
    parser.add_argument("--augmentation", "-a", help="Specific augmentation to apply")

    args = parser.parse_args()
    input_path = Path(args.input)

    if input_path.is_dir():
        output = args.output or str(input_path) + "_augmented"
        augment_dataset(str(input_path), output, args.count)
    else:
        img = Image.open(input_path)
        if args.augmentation:
            aug_funcs = {
                "flip_h": flip_horizontal,
                "flip_v": flip_vertical,
                "rotate_90": rotate_90,
                "silhouette": create_silhouette,
            }
            if args.augmentation in aug_funcs:
                result = aug_funcs[args.augmentation](img)
            else:
                result, _ = apply_random_augmentation(img)
        else:
            result, aug_name = apply_random_augmentation(img)
            print(f"Applied: {aug_name}")

        output = args.output or f"{input_path.stem}_aug.png"
        result.save(output)
        print(f"Saved: {output}")


if __name__ == "__main__":
    main()
