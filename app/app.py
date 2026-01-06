"""
PixelForge - Gradio Web Interface
Generate pixel art game sprites with AI
"""

import os
import sys

# Set HuggingFace cache to D drive
os.environ['HF_HOME'] = 'D:\\huggingface_cache'
os.environ['TRANSFORMERS_CACHE'] = 'D:\\huggingface_cache'

import torch
import gradio as gr
from pathlib import Path
from PIL import Image

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler
from peft import PeftModel


# Global pipeline variable
pipe = None


def load_model(use_lora: bool = True):
    """Load the Stable Diffusion model with optional LoRA weights"""
    global pipe

    print("Loading model...")

    base_model = "runwayml/stable-diffusion-v1-5"
    lora_path = Path(__file__).parent.parent / "models" / "pixelforge-lora"

    # Load base pipeline
    pipe = StableDiffusionPipeline.from_pretrained(
        base_model,
        torch_dtype=torch.float16,
        safety_checker=None,
    )

    # Use faster scheduler
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)

    # Load LoRA if available
    if use_lora and lora_path.exists():
        print(f"Loading LoRA weights from {lora_path}")
        pipe.unet = PeftModel.from_pretrained(pipe.unet, lora_path)
        print("LoRA weights loaded!")
    else:
        print("Using base model (no LoRA weights found)")

    # Move to GPU if available
    if torch.cuda.is_available():
        pipe = pipe.to("cuda")
        print("Using GPU:", torch.cuda.get_device_name(0))
    else:
        print("Using CPU (slower)")

    # Enable memory optimizations
    pipe.enable_attention_slicing()

    print("Model loaded successfully!")
    return pipe


def generate_sprite(
    prompt: str,
    negative_prompt: str = "",
    num_inference_steps: int = 30,
    guidance_scale: float = 7.5,
    seed: int = -1,
    style: str = "16-bit retro",
):
    """Generate a pixel art sprite from text prompt"""
    global pipe

    if pipe is None:
        load_model()

    # Enhance prompt with pixel art keywords
    style_prompts = {
        "16-bit retro": "pixel art, 16-bit style, retro gaming, game sprite, pixelated",
        "8-bit classic": "pixel art, 8-bit style, NES style, classic gaming, low resolution sprite",
        "Modern pixel": "pixel art, modern pixel art style, detailed sprite, indie game style",
        "Isometric": "isometric pixel art, game asset, isometric sprite, pixel art style",
    }

    style_suffix = style_prompts.get(style, style_prompts["16-bit retro"])
    full_prompt = f"{prompt}, {style_suffix}"

    # Default negative prompt for better quality
    if not negative_prompt:
        negative_prompt = "blurry, low quality, photorealistic, 3d render, photograph, text, watermark, signature"

    # Set seed
    if seed == -1:
        seed = torch.randint(0, 2**32 - 1, (1,)).item()

    generator = torch.Generator(device="cuda" if torch.cuda.is_available() else "cpu")
    generator.manual_seed(seed)

    # Generate image
    with torch.inference_mode():
        result = pipe(
            prompt=full_prompt,
            negative_prompt=negative_prompt,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            generator=generator,
            width=512,
            height=512,
        )

    image = result.images[0]

    return image, f"Seed: {seed}"


def create_interface():
    """Create the Gradio interface"""

    # Custom CSS for gaming aesthetic
    css = """
    .gradio-container {
        font-family: 'Press Start 2P', 'Courier New', monospace !important;
    }
    .title {
        text-align: center;
        color: #00ff00;
        text-shadow: 2px 2px #000;
    }
    """

    with gr.Blocks(css=css, title="PixelForge AI") as demo:
        gr.Markdown(
            """
            # PixelForge AI
            ### Generate Pixel Art Game Sprites with AI

            Enter a description of the sprite you want to create!
            """
        )

        with gr.Row():
            with gr.Column(scale=1):
                prompt = gr.Textbox(
                    label="Prompt",
                    placeholder="A warrior knight with golden armor and sword...",
                    lines=3,
                )

                negative_prompt = gr.Textbox(
                    label="Negative Prompt (optional)",
                    placeholder="Things to avoid in the image...",
                    lines=2,
                )

                style = gr.Dropdown(
                    label="Style",
                    choices=["16-bit retro", "8-bit classic", "Modern pixel", "Isometric"],
                    value="16-bit retro",
                )

                with gr.Row():
                    steps = gr.Slider(
                        label="Inference Steps",
                        minimum=10,
                        maximum=50,
                        value=30,
                        step=5,
                    )

                    guidance = gr.Slider(
                        label="Guidance Scale",
                        minimum=1,
                        maximum=20,
                        value=7.5,
                        step=0.5,
                    )

                seed = gr.Number(
                    label="Seed (-1 for random)",
                    value=-1,
                    precision=0,
                )

                generate_btn = gr.Button("Generate Sprite", variant="primary")

            with gr.Column(scale=1):
                output_image = gr.Image(
                    label="Generated Sprite",
                    type="pil",
                )
                seed_output = gr.Textbox(label="Seed Used")

        # Example prompts
        gr.Examples(
            examples=[
                ["A brave knight character with silver armor and a magical sword, heroic pose"],
                ["A cute slime monster enemy, green and bouncy, game enemy"],
                ["A mystical wizard character with purple robes and glowing staff"],
                ["A treasure chest with gold coins, game item, shiny"],
                ["A fierce dragon boss with red scales and fire breath, game boss"],
                ["A ninja character in black outfit with katana, stealthy pose"],
                ["A health potion in a red glass bottle, game item"],
                ["A skeleton warrior enemy with rusty sword and shield"],
            ],
            inputs=[prompt],
        )

        # Connect button to function
        generate_btn.click(
            fn=generate_sprite,
            inputs=[prompt, negative_prompt, steps, guidance, seed, style],
            outputs=[output_image, seed_output],
        )

        gr.Markdown(
            """
            ---
            ### Tips for better results:
            - Be specific about what you want (character type, colors, pose)
            - Use gaming terms like "sprite", "character", "enemy", "item"
            - Try different styles for different aesthetics
            - Use the seed to reproduce results you like

            **Made with PixelForge AI**
            """
        )

    return demo


if __name__ == "__main__":
    # Load model on startup
    print("=" * 50)
    print("PixelForge AI - Pixel Art Generator")
    print("=" * 50)

    load_model()

    # Create and launch interface
    demo = create_interface()
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,  # Set to True to get a public link
    )
