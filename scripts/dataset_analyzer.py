"""
PixelForge - Dataset Analyzer
Analyze training datasets for quality and statistics
"""

import os
from pathlib import Path
from PIL import Image
from collections import Counter, defaultdict
import json
from typing import Dict, List, Any
import statistics


def analyze_image(image_path: Path) -> Dict[str, Any]:
    """Analyze a single image for statistics"""
    try:
        with Image.open(image_path) as img:
            # Basic info
            info = {
                "path": str(image_path),
                "filename": image_path.name,
                "width": img.width,
                "height": img.height,
                "aspect_ratio": round(img.width / img.height, 3),
                "mode": img.mode,
                "format": img.format,
                "file_size_kb": round(image_path.stat().st_size / 1024, 2)
            }

            # Color analysis
            if img.mode in ["RGB", "RGBA"]:
                img_rgb = img.convert("RGBA")
                pixels = list(img_rgb.getdata())
                unique_colors = set()
                transparent_count = 0

                for pixel in pixels:
                    if len(pixel) == 4 and pixel[3] == 0:
                        transparent_count += 1
                    else:
                        unique_colors.add(pixel[:3])

                info["unique_colors"] = len(unique_colors)
                info["total_pixels"] = len(pixels)
                info["transparent_pixels"] = transparent_count
                info["transparency_ratio"] = round(transparent_count / len(pixels), 3)

            return info

    except Exception as e:
        return {
            "path": str(image_path),
            "error": str(e)
        }


def analyze_captions(captions_dir: Path) -> Dict[str, Any]:
    """Analyze caption files"""
    caption_lengths = []
    word_freq = Counter()
    total_captions = 0

    for caption_file in captions_dir.glob("*.txt"):
        try:
            with open(caption_file, "r", encoding="utf-8") as f:
                caption = f.read().strip()
                caption_lengths.append(len(caption))
                words = caption.lower().split()
                word_freq.update(words)
                total_captions += 1
        except:
            pass

    if not caption_lengths:
        return {"error": "No captions found"}

    return {
        "total_captions": total_captions,
        "avg_length": round(statistics.mean(caption_lengths), 1),
        "min_length": min(caption_lengths),
        "max_length": max(caption_lengths),
        "std_length": round(statistics.stdev(caption_lengths), 1) if len(caption_lengths) > 1 else 0,
        "top_words": word_freq.most_common(20),
        "unique_words": len(word_freq)
    }


def analyze_dataset(
    data_dir: str,
    output_file: str = None
) -> Dict[str, Any]:
    """
    Perform comprehensive dataset analysis.

    Args:
        data_dir: Path to dataset directory
        output_file: Optional path to save JSON report

    Returns:
        Dictionary with analysis results
    """
    data_dir = Path(data_dir)

    # Find all images
    image_extensions = ["*.png", "*.jpg", "*.jpeg", "*.webp"]
    all_images = []
    for ext in image_extensions:
        all_images.extend(data_dir.rglob(ext))

    print(f"Found {len(all_images)} images...")

    # Analyze each image
    image_analyses = []
    for img_path in all_images:
        analysis = analyze_image(img_path)
        if "error" not in analysis:
            image_analyses.append(analysis)

    # Aggregate statistics
    widths = [a["width"] for a in image_analyses]
    heights = [a["height"] for a in image_analyses]
    aspect_ratios = [a["aspect_ratio"] for a in image_analyses]
    file_sizes = [a["file_size_kb"] for a in image_analyses]
    color_counts = [a.get("unique_colors", 0) for a in image_analyses]

    size_distribution = Counter()
    for a in image_analyses:
        size_key = f"{a['width']}x{a['height']}"
        size_distribution[size_key] += 1

    mode_distribution = Counter(a["mode"] for a in image_analyses)
    format_distribution = Counter(a["format"] for a in image_analyses if a.get("format"))

    results = {
        "summary": {
            "total_images": len(all_images),
            "valid_images": len(image_analyses),
            "failed_images": len(all_images) - len(image_analyses),
        },
        "dimensions": {
            "avg_width": round(statistics.mean(widths), 1) if widths else 0,
            "avg_height": round(statistics.mean(heights), 1) if heights else 0,
            "min_width": min(widths) if widths else 0,
            "max_width": max(widths) if widths else 0,
            "min_height": min(heights) if heights else 0,
            "max_height": max(heights) if heights else 0,
            "avg_aspect_ratio": round(statistics.mean(aspect_ratios), 3) if aspect_ratios else 0,
        },
        "file_stats": {
            "total_size_mb": round(sum(file_sizes) / 1024, 2),
            "avg_size_kb": round(statistics.mean(file_sizes), 2) if file_sizes else 0,
            "min_size_kb": round(min(file_sizes), 2) if file_sizes else 0,
            "max_size_kb": round(max(file_sizes), 2) if file_sizes else 0,
        },
        "color_stats": {
            "avg_unique_colors": round(statistics.mean(color_counts), 1) if color_counts else 0,
            "min_colors": min(color_counts) if color_counts else 0,
            "max_colors": max(color_counts) if color_counts else 0,
        },
        "distributions": {
            "sizes": dict(size_distribution.most_common(10)),
            "modes": dict(mode_distribution),
            "formats": dict(format_distribution),
        }
    }

    # Check for captions
    captions_dir = data_dir / "captions"
    if captions_dir.exists():
        results["captions"] = analyze_captions(captions_dir)

    # Save report
    if output_file:
        with open(output_file, "w") as f:
            json.dump(results, f, indent=2)
        print(f"Report saved to: {output_file}")

    return results


def print_report(results: Dict[str, Any]):
    """Print formatted analysis report"""
    print("\n" + "=" * 50)
    print("DATASET ANALYSIS REPORT")
    print("=" * 50)

    summary = results["summary"]
    print(f"\n📊 SUMMARY")
    print(f"   Total images: {summary['total_images']}")
    print(f"   Valid images: {summary['valid_images']}")
    print(f"   Failed: {summary['failed_images']}")

    dims = results["dimensions"]
    print(f"\n📐 DIMENSIONS")
    print(f"   Average: {dims['avg_width']:.0f} x {dims['avg_height']:.0f}")
    print(f"   Width range: {dims['min_width']} - {dims['max_width']}")
    print(f"   Height range: {dims['min_height']} - {dims['max_height']}")

    files = results["file_stats"]
    print(f"\n💾 FILE STATS")
    print(f"   Total size: {files['total_size_mb']:.2f} MB")
    print(f"   Average: {files['avg_size_kb']:.2f} KB")

    colors = results["color_stats"]
    print(f"\n🎨 COLORS")
    print(f"   Average unique colors: {colors['avg_unique_colors']:.0f}")
    print(f"   Range: {colors['min_colors']} - {colors['max_colors']}")

    if "captions" in results:
        captions = results["captions"]
        print(f"\n📝 CAPTIONS")
        print(f"   Total: {captions['total_captions']}")
        print(f"   Average length: {captions['avg_length']:.0f} chars")
        print(f"   Unique words: {captions['unique_words']}")

    print("\n" + "=" * 50)


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Analyze training dataset")
    parser.add_argument("data_dir", help="Path to dataset directory")
    parser.add_argument("--output", "-o", help="Save report to JSON file")

    args = parser.parse_args()

    results = analyze_dataset(args.data_dir, args.output)
    print_report(results)


if __name__ == "__main__":
    main()
