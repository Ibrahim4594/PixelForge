"""
PixelForge - Model Comparison Tool
Compare outputs between different models/checkpoints
"""

import os
os.environ['HF_HOME'] = 'D:\\huggingface_cache'
os.environ['TRANSFORMERS_CACHE'] = 'D:\\huggingface_cache'

import torch
from pathlib import Path
from PIL import Image
from typing import List, Dict, Optional
import json
from datetime import datetime


class ModelComparator:
    """Compare outputs from different model configurations"""

    def __init__(self, output_dir: str = None):
        self.output_dir = Path(output_dir) if output_dir else Path("./comparisons")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.results = []

    def load_base_pipeline(self):
        """Load base Stable Diffusion pipeline"""
        from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler

        pipe = StableDiffusionPipeline.from_pretrained(
            "runwayml/stable-diffusion-v1-5",
            torch_dtype=torch.float16,
            safety_checker=None,
        )
        pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)

        if torch.cuda.is_available():
            pipe = pipe.to("cuda")
        pipe.enable_attention_slicing()

        return pipe

    def add_lora(self, pipe, lora_path: str, name: str = "LoRA"):
        """Add LoRA weights to pipeline"""
        from peft import PeftModel

        if Path(lora_path).exists():
            pipe.unet = PeftModel.from_pretrained(pipe.unet, lora_path)
            return True, name
        return False, None

    def generate_comparison(
        self,
        prompt: str,
        configs: List[Dict],
        seed: int = 42,
        steps: int = 30,
        guidance: float = 7.5
    ) -> Dict:
        """
        Generate images with different configurations.

        Args:
            prompt: Text prompt
            configs: List of config dicts with 'name' and optional 'lora_path'
            seed: Random seed for reproducibility
            steps: Number of inference steps
            guidance: Guidance scale

        Returns:
            Comparison results with paths
        """
        results = {
            "prompt": prompt,
            "seed": seed,
            "steps": steps,
            "guidance": guidance,
            "timestamp": datetime.now().isoformat(),
            "images": []
        }

        for config in configs:
            name = config.get("name", "unknown")
            lora_path = config.get("lora_path")

            print(f"\nGenerating with config: {name}")

            # Load fresh pipeline
            pipe = self.load_base_pipeline()

            # Add LoRA if specified
            if lora_path:
                success, _ = self.add_lora(pipe, lora_path, name)
                if not success:
                    print(f"  Warning: Could not load LoRA from {lora_path}")

            # Generate
            generator = torch.Generator(device="cuda" if torch.cuda.is_available() else "cpu")
            generator.manual_seed(seed)

            with torch.inference_mode():
                result = pipe(
                    prompt=prompt,
                    negative_prompt="blurry, photorealistic, 3d render",
                    num_inference_steps=steps,
                    guidance_scale=guidance,
                    generator=generator,
                )

            image = result.images[0]

            # Save image
            safe_name = name.replace(" ", "_").lower()
            image_path = self.output_dir / f"{safe_name}_{seed}.png"
            image.save(image_path)

            results["images"].append({
                "config_name": name,
                "path": str(image_path),
                "has_lora": lora_path is not None
            })

            # Clean up
            del pipe
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        self.results.append(results)
        return results

    def create_comparison_grid(
        self,
        image_paths: List[str],
        labels: List[str] = None,
        output_path: str = None
    ) -> Image.Image:
        """Create a side-by-side comparison grid"""
        images = [Image.open(p) for p in image_paths]

        # Assume all same size
        w, h = images[0].size
        padding = 10
        label_height = 30 if labels else 0

        grid_width = len(images) * w + (len(images) + 1) * padding
        grid_height = h + 2 * padding + label_height

        grid = Image.new("RGB", (grid_width, grid_height), (255, 255, 255))

        for i, img in enumerate(images):
            x = padding + i * (w + padding)
            y = padding
            grid.paste(img, (x, y))

        if output_path:
            grid.save(output_path)
            print(f"Comparison grid saved: {output_path}")

        return grid

    def save_report(self, filename: str = "comparison_report.json"):
        """Save all comparison results"""
        report_path = self.output_dir / filename
        with open(report_path, "w") as f:
            json.dump(self.results, f, indent=2)
        print(f"Report saved: {report_path}")


def quick_compare(
    prompt: str,
    lora_path: str = None,
    seed: int = 42
) -> Dict:
    """Quick comparison between base model and LoRA"""
    comparator = ModelComparator()

    configs = [
        {"name": "Base SD 1.5"},
    ]

    if lora_path:
        configs.append({"name": "With LoRA", "lora_path": lora_path})

    return comparator.generate_comparison(prompt, configs, seed=seed)


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Compare model outputs")
    parser.add_argument("prompt", help="Generation prompt")
    parser.add_argument("--lora", "-l", help="LoRA weights path")
    parser.add_argument("--seed", "-s", type=int, default=42)
    parser.add_argument("--output", "-o", default="./comparisons")

    args = parser.parse_args()

    comparator = ModelComparator(args.output)

    configs = [{"name": "Base Model"}]
    if args.lora:
        configs.append({"name": "With LoRA", "lora_path": args.lora})

    results = comparator.generate_comparison(
        prompt=args.prompt,
        configs=configs,
        seed=args.seed
    )

    # Create comparison grid
    if len(results["images"]) > 1:
        paths = [r["path"] for r in results["images"]]
        labels = [r["config_name"] for r in results["images"]]
        comparator.create_comparison_grid(
            paths, labels,
            output_path=str(comparator.output_dir / "comparison_grid.png")
        )

    comparator.save_report()


if __name__ == "__main__":
    main()
