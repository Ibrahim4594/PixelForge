"""
PixelForge - Batch Generation Script
Generate multiple sprites from a list of prompts
"""

import os

# Set HuggingFace cache to D drive
os.environ['HF_HOME'] = 'D:\\huggingface_cache'
os.environ['TRANSFORMERS_CACHE'] = 'D:\\huggingface_cache'

import torch
import json
from pathlib import Path
from datetime import datetime
from tqdm import tqdm
from PIL import Image
from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler
from peft import PeftModel


def batch_generate(
    prompts: list,
    output_dir: str = None,
    use_lora: bool = True,
    steps: int = 30,
    guidance: float = 7.5,
    batch_size: int = 1,
    base_seed: int = -1,
):
    """Generate sprites for multiple prompts"""

    base_model = "runwayml/stable-diffusion-v1-5"
    lora_path = Path(__file__).parent.parent / "models" / "pixelforge-lora"

    if output_dir is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = Path(__file__).parent.parent / "outputs" / f"batch_{timestamp}"

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Loading model...")

    # Load pipeline
    pipe = StableDiffusionPipeline.from_pretrained(
        base_model,
        torch_dtype=torch.float16,
        safety_checker=None,
    )

    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)

    # Load LoRA
    if use_lora and lora_path.exists():
        print("Loading LoRA weights...")
        pipe.unet = PeftModel.from_pretrained(pipe.unet, lora_path)

    # Move to GPU
    if torch.cuda.is_available():
        pipe = pipe.to("cuda")

    pipe.enable_attention_slicing()

    # Set base seed
    if base_seed == -1:
        base_seed = torch.randint(0, 2**32 - 1, (1,)).item()

    results = []
    print(f"\nGenerating {len(prompts)} sprites...")

    for idx, prompt in enumerate(tqdm(prompts, desc="Generating")):
        # Enhance prompt
        full_prompt = f"{prompt}, pixel art, 16-bit style, game sprite, retro gaming"
        negative_prompt = "blurry, low quality, photorealistic, 3d render, photograph"

        # Unique seed for each image
        seed = base_seed + idx
        generator = torch.Generator(device="cuda" if torch.cuda.is_available() else "cpu")
        generator.manual_seed(seed)

        # Generate
        with torch.inference_mode():
            result = pipe(
                prompt=full_prompt,
                negative_prompt=negative_prompt,
                num_inference_steps=steps,
                guidance_scale=guidance,
                generator=generator,
                width=512,
                height=512,
            )

        image = result.images[0]

        # Save image
        filename = f"sprite_{idx:04d}_{seed}.png"
        image_path = output_dir / filename
        image.save(image_path)

        # Save metadata
        metadata = {
            "prompt": prompt,
            "full_prompt": full_prompt,
            "seed": seed,
            "steps": steps,
            "guidance": guidance,
        }

        results.append({
            "path": str(image_path),
            "metadata": metadata
        })

    # Save batch metadata
    batch_meta_path = output_dir / "batch_metadata.json"
    with open(batch_meta_path, "w") as f:
        json.dump({
            "total_images": len(results),
            "base_seed": base_seed,
            "results": results
        }, f, indent=2)

    print(f"\nGenerated {len(results)} images to: {output_dir}")
    return results


def load_prompts_from_file(file_path: str) -> list:
    """Load prompts from a text file (one per line)"""
    with open(file_path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Batch generate sprites")
    parser.add_argument("--prompts-file", "-f", type=str, help="File with prompts (one per line)")
    parser.add_argument("--output", "-o", type=str, help="Output directory")
    parser.add_argument("--no-lora", action="store_true", help="Don't use LoRA")
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--guidance", type=float, default=7.5)
    parser.add_argument("--seed", type=int, default=-1)

    args = parser.parse_args()

    # Default prompts if no file specified
    default_prompts = [
        "a brave knight with golden armor",
        "a fire mage casting spell",
        "a green slime monster",
        "a treasure chest with gold",
        "a dragon boss with wings",
    ]

    if args.prompts_file:
        prompts = load_prompts_from_file(args.prompts_file)
    else:
        prompts = default_prompts

    batch_generate(
        prompts=prompts,
        output_dir=args.output,
        use_lora=not args.no_lora,
        steps=args.steps,
        guidance=args.guidance,
        base_seed=args.seed,
    )
