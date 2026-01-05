"""
PixelForge - Configuration Settings
Centralized configuration for the entire project
"""

import os
from pathlib import Path
from dataclasses import dataclass
from typing import Optional


# Base paths
PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
SCRIPTS_DIR = PROJECT_ROOT / "scripts"

# Data subdirectories
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
CAPTIONS_DIR = DATA_DIR / "captions"

# Model paths
LORA_WEIGHTS_DIR = MODELS_DIR / "pixelforge-lora"

# HuggingFace cache location
HF_CACHE_DIR = os.environ.get("HF_HOME", "D:\\huggingface_cache")


@dataclass
class TrainingConfig:
    """Configuration for LoRA training"""
    base_model: str = "runwayml/stable-diffusion-v1-5"
    num_epochs: int = 100
    batch_size: int = 1
    learning_rate: float = 1e-4
    lora_rank: int = 4
    lora_alpha: int = 4
    gradient_accumulation_steps: int = 4
    mixed_precision: str = "fp16"
    seed: int = 42
    save_steps: int = 0  # 0 = only save at end
    resolution: int = 512


@dataclass
class GenerationConfig:
    """Configuration for image generation"""
    base_model: str = "runwayml/stable-diffusion-v1-5"
    num_inference_steps: int = 30
    guidance_scale: float = 7.5
    width: int = 512
    height: int = 512
    use_lora: bool = True


@dataclass
class StylePreset:
    """Style preset for generation"""
    name: str
    prompt_suffix: str
    negative_prompt: str


# Default style presets
STYLE_PRESETS = {
    "16-bit retro": StylePreset(
        name="16-bit retro",
        prompt_suffix="pixel art, 16-bit style, retro gaming, game sprite, pixelated",
        negative_prompt="blurry, low quality, photorealistic, 3d render, photograph"
    ),
    "8-bit classic": StylePreset(
        name="8-bit classic",
        prompt_suffix="pixel art, 8-bit style, NES style, classic gaming, low resolution sprite",
        negative_prompt="blurry, high resolution, photorealistic, 3d render"
    ),
    "modern pixel": StylePreset(
        name="modern pixel",
        prompt_suffix="pixel art, modern pixel art style, detailed sprite, indie game style",
        negative_prompt="blurry, photorealistic, 3d render, photograph"
    ),
    "isometric": StylePreset(
        name="isometric",
        prompt_suffix="isometric pixel art, game asset, isometric sprite, pixel art style",
        negative_prompt="blurry, flat, photorealistic, 3d render"
    ),
}


def ensure_directories():
    """Create all necessary directories if they don't exist"""
    directories = [
        DATA_DIR,
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        CAPTIONS_DIR,
        MODELS_DIR,
        OUTPUTS_DIR,
    ]
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)


def get_device():
    """Get the best available device for computation"""
    import torch
    if torch.cuda.is_available():
        return "cuda"
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"
