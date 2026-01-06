"""
PixelForge - Quick Generation Script
Generate pixel art sprites from command line
"""

import os

# Set HuggingFace cache to D drive
os.environ['HF_HOME'] = 'D:\\huggingface_cache'
os.environ['TRANSFORMERS_CACHE'] = 'D:\\huggingface_cache'

import torch
from pathlib import Path
from PIL import Image
from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler
from peft import PeftModel


def generate(
    prompt: str,
    output_path: str = None,
    use_lora: bool = True,
    steps: int = 30,
    guidance: float = 7.5,
    seed: int = -1,
):
    """Generate a pixel art sprite"""

    base_model = "runwayml/stable-diffusion-v1-5"
    lora_path = Path(__file__).parent.parent / "models" / "pixelforge-lora"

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

    # Enhance prompt
    full_prompt = f"{prompt}, pixel art, 16-bit style, game sprite, retro gaming"
    negative_prompt = "blurry, low quality, photorealistic, 3d render, photograph"

    # Set seed
    if seed == -1:
        seed = torch.randint(0, 2**32 - 1, (1,)).item()

    generator = torch.Generator(device="cuda" if torch.cuda.is_available() else "cpu")
    generator.manual_seed(seed)

    print(f"Generating with seed {seed}...")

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

    # Save
    if output_path is None:
        output_dir = Path(__file__).parent.parent / "outputs"
        output_dir.mkdir(exist_ok=True)
        output_path = output_dir / f"sprite_{seed}.png"

    image.save(output_path)
    print(f"Saved to: {output_path}")

    return image


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("prompt", type=str, help="What to generate")
    parser.add_argument("--output", "-o", type=str, help="Output path")
    parser.add_argument("--no-lora", action="store_true", help="Don't use LoRA")
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--guidance", type=float, default=7.5)
    parser.add_argument("--seed", type=int, default=-1)

    args = parser.parse_args()

    generate(
        prompt=args.prompt,
        output_path=args.output,
        use_lora=not args.no_lora,
        steps=args.steps,
        guidance=args.guidance,
        seed=args.seed,
    )
