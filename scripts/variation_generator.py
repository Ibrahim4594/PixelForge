"""
PixelForge - Variation Generator
Generate multiple variations of a sprite concept
"""

import os
os.environ['HF_HOME'] = 'D:\\huggingface_cache'
os.environ['TRANSFORMERS_CACHE'] = 'D:\\huggingface_cache'

import torch
from pathlib import Path
from PIL import Image
from typing import List, Dict, Optional, Tuple
import json
from datetime import datetime
import random


def generate_seed_variations(
    pipe,
    prompt: str,
    num_variations: int = 4,
    base_seed: int = None,
    steps: int = 30,
    guidance: float = 7.5
) -> List[Tuple[Image.Image, int]]:
    """Generate variations using different seeds"""
    if base_seed is None:
        base_seed = random.randint(0, 2**32 - 1)

    results = []
    device = "cuda" if torch.cuda.is_available() else "cpu"

    for i in range(num_variations):
        seed = base_seed + i * 1000

        generator = torch.Generator(device=device).manual_seed(seed)

        with torch.inference_mode():
            result = pipe(
                prompt=prompt,
                negative_prompt="blurry, photorealistic, 3d render",
                num_inference_steps=steps,
                guidance_scale=guidance,
                generator=generator,
            )

        results.append((result.images[0], seed))

    return results


def generate_guidance_variations(
    pipe,
    prompt: str,
    seed: int,
    guidance_values: List[float] = None,
    steps: int = 30
) -> List[Tuple[Image.Image, float]]:
    """Generate variations with different guidance scales"""
    if guidance_values is None:
        guidance_values = [5.0, 7.5, 10.0, 12.5]

    results = []
    device = "cuda" if torch.cuda.is_available() else "cpu"

    for guidance in guidance_values:
        generator = torch.Generator(device=device).manual_seed(seed)

        with torch.inference_mode():
            result = pipe(
                prompt=prompt,
                negative_prompt="blurry, photorealistic, 3d render",
                num_inference_steps=steps,
                guidance_scale=guidance,
                generator=generator,
            )

        results.append((result.images[0], guidance))

    return results


def generate_prompt_variations(
    pipe,
    base_prompt: str,
    modifiers: List[str],
    seed: int,
    steps: int = 30,
    guidance: float = 7.5
) -> List[Tuple[Image.Image, str]]:
    """Generate variations with different prompt modifiers"""
    results = []
    device = "cuda" if torch.cuda.is_available() else "cpu"

    for modifier in modifiers:
        full_prompt = f"{base_prompt}, {modifier}"

        generator = torch.Generator(device=device).manual_seed(seed)

        with torch.inference_mode():
            result = pipe(
                prompt=full_prompt,
                negative_prompt="blurry, photorealistic, 3d render",
                num_inference_steps=steps,
                guidance_scale=guidance,
                generator=generator,
            )

        results.append((result.images[0], modifier))

    return results


def create_variation_grid(
    images: List[Image.Image],
    labels: List[str] = None,
    columns: int = 4,
    padding: int = 10
) -> Image.Image:
    """Create a grid of variation images"""
    if not images:
        raise ValueError("No images provided")

    w, h = images[0].size
    rows = (len(images) + columns - 1) // columns

    grid_width = columns * w + (columns + 1) * padding
    grid_height = rows * h + (rows + 1) * padding

    grid = Image.new("RGBA", (grid_width, grid_height), (0, 0, 0, 0))

    for idx, img in enumerate(images):
        row = idx // columns
        col = idx % columns
        x = padding + col * (w + padding)
        y = padding + row * (h + padding)
        grid.paste(img, (x, y))

    return grid


def generate_color_variations(
    image: Image.Image,
    hue_shifts: List[int] = None
) -> List[Tuple[Image.Image, int]]:
    """Generate color variations by shifting hue"""
    import numpy as np

    if hue_shifts is None:
        hue_shifts = [0, 30, 60, 90, 120, 180, 240, 300]

    results = []

    for shift in hue_shifts:
        if image.mode != "RGBA":
            img = image.convert("RGBA")
        else:
            img = image.copy()

        # Convert to HSV
        hsv = img.convert("HSV")
        h, s, v = hsv.split()

        # Shift hue
        h_array = np.array(h)
        h_shifted = (h_array.astype(int) + shift) % 256
        h_new = Image.fromarray(h_shifted.astype(np.uint8), mode="L")

        # Merge back
        hsv_new = Image.merge("HSV", (h_new, s, v))
        rgb_new = hsv_new.convert("RGB")

        # Preserve alpha
        r, g, b = rgb_new.split()
        result = Image.merge("RGBA", (r, g, b, img.split()[3]))

        results.append((result, shift))

    return results


class VariationGenerator:
    """Generate and manage sprite variations"""

    def __init__(self, pipe=None, output_dir: str = None):
        self.pipe = pipe
        self.output_dir = Path(output_dir) if output_dir else Path("./variations")
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def load_pipeline(self):
        """Load generation pipeline"""
        from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler

        self.pipe = StableDiffusionPipeline.from_pretrained(
            "runwayml/stable-diffusion-v1-5",
            torch_dtype=torch.float16,
            safety_checker=None,
        )
        self.pipe.scheduler = DPMSolverMultistepScheduler.from_config(
            self.pipe.scheduler.config
        )
        if torch.cuda.is_available():
            self.pipe = self.pipe.to("cuda")
        self.pipe.enable_attention_slicing()

    def generate_all_variations(
        self,
        prompt: str,
        seed: int = 42
    ) -> Dict:
        """Generate all types of variations for a prompt"""
        if self.pipe is None:
            self.load_pipeline()

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        session_dir = self.output_dir / timestamp
        session_dir.mkdir(parents=True, exist_ok=True)

        results = {
            "prompt": prompt,
            "seed": seed,
            "timestamp": timestamp,
            "variations": {}
        }

        # Seed variations
        print("Generating seed variations...")
        seed_vars = generate_seed_variations(self.pipe, prompt, 4, seed)
        for i, (img, s) in enumerate(seed_vars):
            path = session_dir / f"seed_{s}.png"
            img.save(path)
        results["variations"]["seeds"] = [s for _, s in seed_vars]

        # Guidance variations
        print("Generating guidance variations...")
        guid_vars = generate_guidance_variations(self.pipe, prompt, seed)
        for img, g in guid_vars:
            path = session_dir / f"guidance_{g}.png"
            img.save(path)
        results["variations"]["guidance"] = [g for _, g in guid_vars]

        # Create grid
        all_images = [img for img, _ in seed_vars]
        grid = create_variation_grid(all_images)
        grid.save(session_dir / "grid.png")

        # Save metadata
        with open(session_dir / "variations.json", "w") as f:
            json.dump(results, f, indent=2)

        print(f"Saved variations to: {session_dir}")
        return results


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Generate sprite variations")
    parser.add_argument("prompt", help="Base prompt")
    parser.add_argument("--seed", "-s", type=int, default=42)
    parser.add_argument("--output", "-o", default="./variations")
    parser.add_argument("--type", "-t", choices=["seed", "guidance", "all"], default="seed")

    args = parser.parse_args()

    generator = VariationGenerator(output_dir=args.output)

    if args.type == "all":
        generator.generate_all_variations(args.prompt, args.seed)
    else:
        generator.load_pipeline()
        if args.type == "seed":
            results = generate_seed_variations(generator.pipe, args.prompt, seed=args.seed)
            for img, seed in results:
                img.save(f"variation_seed_{seed}.png")
        elif args.type == "guidance":
            results = generate_guidance_variations(generator.pipe, args.prompt, args.seed)
            for img, g in results:
                img.save(f"variation_guidance_{g}.png")


if __name__ == "__main__":
    main()
