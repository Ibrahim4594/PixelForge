"""
PixelForge - API Wrapper
REST API wrapper for sprite generation
"""

import os
os.environ['HF_HOME'] = 'D:\\huggingface_cache'
os.environ['TRANSFORMERS_CACHE'] = 'D:\\huggingface_cache'

import io
import base64
from typing import Optional, Dict, List, Any
from dataclasses import dataclass, asdict
from pathlib import Path
import json


@dataclass
class GenerationRequest:
    """Request for sprite generation"""
    prompt: str
    negative_prompt: str = "blurry, photorealistic, 3d render"
    style: str = "16bit"
    width: int = 512
    height: int = 512
    steps: int = 30
    guidance_scale: float = 7.5
    seed: int = -1


@dataclass
class GenerationResponse:
    """Response from sprite generation"""
    success: bool
    image_base64: Optional[str] = None
    seed_used: int = 0
    generation_time: float = 0.0
    error: Optional[str] = None
    metadata: Optional[Dict] = None


class PixelForgeAPI:
    """API wrapper for PixelForge sprite generation"""

    def __init__(self, model_path: str = None, device: str = "auto"):
        self.model = None
        self.model_path = model_path
        self.device = device
        self.is_loaded = False

    def load_model(self) -> bool:
        """Load the generation model"""
        try:
            import torch
            from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler

            base_model = "runwayml/stable-diffusion-v1-5"

            self.model = StableDiffusionPipeline.from_pretrained(
                base_model,
                torch_dtype=torch.float16,
                safety_checker=None,
            )

            self.model.scheduler = DPMSolverMultistepScheduler.from_config(
                self.model.scheduler.config
            )

            # Load LoRA if available
            if self.model_path and Path(self.model_path).exists():
                from peft import PeftModel
                self.model.unet = PeftModel.from_pretrained(
                    self.model.unet, self.model_path
                )

            # Device setup
            if self.device == "auto":
                self.device = "cuda" if torch.cuda.is_available() else "cpu"

            self.model = self.model.to(self.device)
            self.model.enable_attention_slicing()
            self.is_loaded = True

            return True

        except Exception as e:
            print(f"Error loading model: {e}")
            return False

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        """Generate a sprite from request"""
        import time

        if not self.is_loaded:
            return GenerationResponse(
                success=False,
                error="Model not loaded. Call load_model() first."
            )

        try:
            import torch
            start_time = time.time()

            # Prepare prompt with style
            style_suffixes = {
                "16bit": ", pixel art, 16-bit style, retro gaming, game sprite",
                "8bit": ", pixel art, 8-bit style, NES style, classic gaming",
                "modern": ", modern pixel art, detailed sprite, indie game",
                "isometric": ", isometric pixel art, game asset",
            }

            full_prompt = request.prompt + style_suffixes.get(request.style, style_suffixes["16bit"])

            # Handle seed
            seed = request.seed
            if seed == -1:
                seed = torch.randint(0, 2**32 - 1, (1,)).item()

            generator = torch.Generator(device=self.device).manual_seed(seed)

            # Generate
            with torch.inference_mode():
                result = self.model(
                    prompt=full_prompt,
                    negative_prompt=request.negative_prompt,
                    width=request.width,
                    height=request.height,
                    num_inference_steps=request.steps,
                    guidance_scale=request.guidance_scale,
                    generator=generator,
                )

            image = result.images[0]
            generation_time = time.time() - start_time

            # Convert to base64
            buffer = io.BytesIO()
            image.save(buffer, format="PNG")
            image_base64 = base64.b64encode(buffer.getvalue()).decode()

            return GenerationResponse(
                success=True,
                image_base64=image_base64,
                seed_used=seed,
                generation_time=round(generation_time, 2),
                metadata={
                    "prompt": full_prompt,
                    "negative_prompt": request.negative_prompt,
                    "style": request.style,
                    "size": f"{request.width}x{request.height}",
                }
            )

        except Exception as e:
            return GenerationResponse(
                success=False,
                error=str(e)
            )

    def generate_batch(
        self,
        prompts: List[str],
        style: str = "16bit",
        **kwargs
    ) -> List[GenerationResponse]:
        """Generate multiple sprites"""
        results = []
        for prompt in prompts:
            request = GenerationRequest(prompt=prompt, style=style, **kwargs)
            response = self.generate(request)
            results.append(response)
        return results

    def health_check(self) -> Dict[str, Any]:
        """Check API health status"""
        import torch

        return {
            "status": "healthy" if self.is_loaded else "not_loaded",
            "model_loaded": self.is_loaded,
            "device": self.device,
            "cuda_available": torch.cuda.is_available(),
            "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        }


def save_response_image(response: GenerationResponse, output_path: str) -> bool:
    """Save generated image from response"""
    if not response.success or not response.image_base64:
        return False

    try:
        image_data = base64.b64decode(response.image_base64)
        with open(output_path, "wb") as f:
            f.write(image_data)
        return True
    except Exception:
        return False


def create_json_response(response: GenerationResponse) -> str:
    """Convert response to JSON string"""
    data = asdict(response)
    return json.dumps(data, indent=2)


if __name__ == "__main__":
    # Demo usage
    api = PixelForgeAPI()
    print("Health check:", api.health_check())

    print("\nTo use the API:")
    print("1. api = PixelForgeAPI(model_path='path/to/lora')")
    print("2. api.load_model()")
    print("3. request = GenerationRequest(prompt='a brave knight')")
    print("4. response = api.generate(request)")
    print("5. save_response_image(response, 'output.png')")
