"""
PixelForge - Quality Metrics
Evaluate quality of generated pixel art sprites
"""

import numpy as np
from PIL import Image
from typing import Dict, Tuple, List
import json


def calculate_sharpness(image: Image.Image) -> float:
    """
    Calculate sharpness score based on edge detection.
    Higher = sharper (better for pixel art)
    """
    from PIL import ImageFilter

    gray = image.convert("L")
    edges = gray.filter(ImageFilter.FIND_EDGES)
    edge_array = np.array(edges)

    # Mean edge intensity
    return float(np.mean(edge_array))


def calculate_color_consistency(image: Image.Image) -> float:
    """
    Calculate how consistent/clean the colors are.
    Pixel art should have distinct color regions.
    """
    img_array = np.array(image.convert("RGB"))

    # Calculate local color variance
    h, w = img_array.shape[:2]
    variances = []

    for y in range(0, h - 1, 2):
        for x in range(0, w - 1, 2):
            block = img_array[y:y+2, x:x+2]
            block_var = np.var(block)
            variances.append(block_var)

    # Lower variance = more consistent
    avg_var = np.mean(variances) if variances else 0
    # Invert and normalize
    consistency = max(0, 100 - avg_var / 100)
    return float(consistency)


def calculate_transparency_ratio(image: Image.Image) -> float:
    """Calculate what percentage of image is transparent"""
    if image.mode != "RGBA":
        return 0.0

    pixels = np.array(image)
    alpha = pixels[:, :, 3]
    transparent = np.sum(alpha == 0)
    total = alpha.size

    return float(transparent / total)


def calculate_color_count(image: Image.Image) -> int:
    """Count unique colors in image"""
    img = image.convert("RGBA")
    pixels = list(img.getdata())

    unique = set()
    for pixel in pixels:
        if len(pixel) == 4 and pixel[3] > 0:  # Ignore transparent
            unique.add(pixel[:3])

    return len(unique)


def calculate_symmetry_score(image: Image.Image) -> float:
    """Calculate horizontal symmetry score"""
    img_array = np.array(image.convert("RGB"))

    # Flip horizontally
    flipped = np.fliplr(img_array)

    # Calculate difference
    diff = np.abs(img_array.astype(float) - flipped.astype(float))
    mean_diff = np.mean(diff)

    # Normalize to 0-100 (0 diff = 100% symmetric)
    symmetry = max(0, 100 - mean_diff)
    return float(symmetry)


def calculate_contrast(image: Image.Image) -> float:
    """Calculate image contrast"""
    gray = np.array(image.convert("L"))

    # Standard deviation of pixel values
    contrast = np.std(gray)
    return float(contrast)


def is_pixel_perfect(image: Image.Image) -> bool:
    """
    Check if image appears to be pixel-perfect
    (no anti-aliasing or blurry edges)
    """
    if image.mode != "RGBA":
        return False

    pixels = np.array(image)
    alpha = pixels[:, :, 3]

    # Check if alpha values are mostly 0 or 255
    semi_transparent = np.sum((alpha > 0) & (alpha < 255))
    total_visible = np.sum(alpha > 0)

    if total_visible == 0:
        return True

    # Less than 5% semi-transparent = pixel perfect
    ratio = semi_transparent / total_visible
    return ratio < 0.05


def evaluate_sprite(image_path: str) -> Dict[str, any]:
    """
    Comprehensive sprite quality evaluation.

    Returns dict with all quality metrics.
    """
    img = Image.open(image_path)

    metrics = {
        "dimensions": {
            "width": img.width,
            "height": img.height,
            "aspect_ratio": round(img.width / img.height, 3)
        },
        "colors": {
            "unique_count": calculate_color_count(img),
            "is_limited_palette": calculate_color_count(img) <= 32
        },
        "quality": {
            "sharpness": round(calculate_sharpness(img), 2),
            "color_consistency": round(calculate_color_consistency(img), 2),
            "contrast": round(calculate_contrast(img), 2),
            "symmetry": round(calculate_symmetry_score(img), 2)
        },
        "pixel_art_traits": {
            "is_pixel_perfect": is_pixel_perfect(img),
            "transparency_ratio": round(calculate_transparency_ratio(img), 3),
            "has_transparency": calculate_transparency_ratio(img) > 0
        }
    }

    # Overall score (weighted average)
    score = (
        min(metrics["quality"]["sharpness"] / 2, 25) +  # Max 25
        metrics["quality"]["color_consistency"] / 4 +     # Max 25
        (25 if metrics["pixel_art_traits"]["is_pixel_perfect"] else 10) +
        (25 if metrics["colors"]["is_limited_palette"] else 15)
    )
    metrics["overall_score"] = round(min(score, 100), 1)

    return metrics


def batch_evaluate(
    image_paths: List[str],
    output_file: str = None
) -> Dict[str, any]:
    """Evaluate multiple sprites and generate report"""
    results = []
    scores = []

    for path in image_paths:
        try:
            metrics = evaluate_sprite(path)
            metrics["file"] = path
            results.append(metrics)
            scores.append(metrics["overall_score"])
        except Exception as e:
            results.append({"file": path, "error": str(e)})

    summary = {
        "total_images": len(image_paths),
        "evaluated": len(scores),
        "average_score": round(np.mean(scores), 1) if scores else 0,
        "min_score": min(scores) if scores else 0,
        "max_score": max(scores) if scores else 0,
        "results": results
    }

    if output_file:
        with open(output_file, "w") as f:
            json.dump(summary, f, indent=2)

    return summary


def main():
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Evaluate sprite quality")
    parser.add_argument("input", help="Image or directory to evaluate")
    parser.add_argument("--output", "-o", help="Save report to JSON")

    args = parser.parse_args()
    input_path = Path(args.input)

    if input_path.is_dir():
        images = list(input_path.glob("*.png"))
        results = batch_evaluate([str(p) for p in images], args.output)
        print(f"\n=== BATCH EVALUATION ===")
        print(f"Images: {results['evaluated']}/{results['total_images']}")
        print(f"Average Score: {results['average_score']}/100")
        print(f"Score Range: {results['min_score']} - {results['max_score']}")
    else:
        metrics = evaluate_sprite(str(input_path))
        print(f"\n=== SPRITE EVALUATION ===")
        print(f"Dimensions: {metrics['dimensions']['width']}x{metrics['dimensions']['height']}")
        print(f"Colors: {metrics['colors']['unique_count']}")
        print(f"Sharpness: {metrics['quality']['sharpness']}")
        print(f"Consistency: {metrics['quality']['color_consistency']}")
        print(f"Pixel Perfect: {metrics['pixel_art_traits']['is_pixel_perfect']}")
        print(f"\nOVERALL SCORE: {metrics['overall_score']}/100")


if __name__ == "__main__":
    main()
