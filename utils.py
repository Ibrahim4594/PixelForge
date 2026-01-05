"""
PixelForge - Utility Functions
Common utilities used across the project
"""

import os
import sys
import json
import logging
import hashlib
from pathlib import Path
from datetime import datetime
from typing import Optional, Dict, Any, List, Tuple
from PIL import Image
import torch


def setup_logging(
    name: str = "pixelforge",
    level: int = logging.INFO,
    log_file: Optional[str] = None
) -> logging.Logger:
    """Set up logging with consistent formatting"""
    logger = logging.getLogger(name)
    logger.setLevel(level)

    formatter = logging.Formatter(
        "[%(asctime)s] %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # File handler (optional)
    if log_file:
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def get_gpu_memory_info() -> Dict[str, float]:
    """Get GPU memory information in GB"""
    if not torch.cuda.is_available():
        return {"available": False}

    device = torch.cuda.current_device()
    total = torch.cuda.get_device_properties(device).total_memory / 1e9
    allocated = torch.cuda.memory_allocated(device) / 1e9
    cached = torch.cuda.memory_reserved(device) / 1e9
    free = total - allocated

    return {
        "available": True,
        "total_gb": round(total, 2),
        "allocated_gb": round(allocated, 2),
        "cached_gb": round(cached, 2),
        "free_gb": round(free, 2),
        "device_name": torch.cuda.get_device_name(device)
    }


def clear_gpu_memory():
    """Clear GPU memory cache"""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def generate_unique_filename(
    prefix: str = "sprite",
    extension: str = "png",
    include_timestamp: bool = True
) -> str:
    """Generate a unique filename"""
    if include_timestamp:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return f"{prefix}_{timestamp}.{extension}"
    else:
        import uuid
        return f"{prefix}_{uuid.uuid4().hex[:8]}.{extension}"


def calculate_image_hash(image_path: Path) -> str:
    """Calculate MD5 hash of an image file"""
    with open(image_path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def validate_image(image_path: Path) -> Tuple[bool, str]:
    """Validate that a file is a valid image"""
    try:
        with Image.open(image_path) as img:
            img.verify()
        return True, "Valid image"
    except Exception as e:
        return False, str(e)


def resize_image_preserve_aspect(
    image: Image.Image,
    target_size: int,
    resample: int = Image.LANCZOS
) -> Image.Image:
    """Resize image while preserving aspect ratio"""
    width, height = image.size
    ratio = min(target_size / width, target_size / height)
    new_size = (int(width * ratio), int(height * ratio))
    return image.resize(new_size, resample)


def pad_image_to_square(
    image: Image.Image,
    target_size: int,
    fill_color: Tuple[int, int, int] = (255, 255, 255)
) -> Image.Image:
    """Pad image to make it square"""
    width, height = image.size
    new_image = Image.new("RGB", (target_size, target_size), fill_color)
    paste_x = (target_size - width) // 2
    paste_y = (target_size - height) // 2
    new_image.paste(image, (paste_x, paste_y))
    return new_image


def save_generation_metadata(
    output_path: Path,
    prompt: str,
    seed: int,
    config: Dict[str, Any]
) -> Path:
    """Save metadata for a generated image"""
    metadata = {
        "prompt": prompt,
        "seed": seed,
        "timestamp": datetime.now().isoformat(),
        "config": config
    }

    metadata_path = output_path.with_suffix(".json")
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)

    return metadata_path


def count_model_parameters(model: torch.nn.Module) -> Dict[str, int]:
    """Count trainable and total parameters in a model"""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen = total - trainable

    return {
        "total": total,
        "trainable": trainable,
        "frozen": frozen,
        "trainable_percent": round(trainable / total * 100, 4) if total > 0 else 0
    }


def format_time(seconds: float) -> str:
    """Format seconds into human readable string"""
    if seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        minutes = seconds / 60
        return f"{minutes:.1f}m"
    else:
        hours = seconds / 3600
        return f"{hours:.1f}h"


def get_safe_filename(filename: str) -> str:
    """Convert string to safe filename"""
    # Remove or replace invalid characters
    invalid_chars = '<>:"/\\|?*'
    for char in invalid_chars:
        filename = filename.replace(char, "_")
    # Limit length
    return filename[:200]
