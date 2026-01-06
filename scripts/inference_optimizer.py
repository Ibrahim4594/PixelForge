"""
PixelForge - Inference Optimizer
Optimize model inference for faster sprite generation
"""

import os
os.environ['HF_HOME'] = 'D:\\huggingface_cache'
os.environ['TRANSFORMERS_CACHE'] = 'D:\\huggingface_cache'

import torch
from typing import Optional, Dict, Any
from contextlib import contextmanager
import time


class InferenceOptimizer:
    """Optimize inference performance for Stable Diffusion"""

    def __init__(self, pipe):
        self.pipe = pipe
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.optimizations_applied = []

    def enable_memory_efficient_attention(self) -> bool:
        """Enable xformers memory efficient attention if available"""
        try:
            self.pipe.enable_xformers_memory_efficient_attention()
            self.optimizations_applied.append("xformers")
            return True
        except Exception:
            return False

    def enable_attention_slicing(self, slice_size: str = "auto") -> bool:
        """Enable attention slicing for lower VRAM usage"""
        try:
            self.pipe.enable_attention_slicing(slice_size)
            self.optimizations_applied.append("attention_slicing")
            return True
        except Exception:
            return False

    def enable_vae_slicing(self) -> bool:
        """Enable VAE slicing for large batches"""
        try:
            self.pipe.enable_vae_slicing()
            self.optimizations_applied.append("vae_slicing")
            return True
        except Exception:
            return False

    def enable_model_cpu_offload(self) -> bool:
        """Enable CPU offloading for very low VRAM"""
        try:
            self.pipe.enable_model_cpu_offload()
            self.optimizations_applied.append("cpu_offload")
            return True
        except Exception:
            return False

    def compile_model(self) -> bool:
        """Compile UNet with torch.compile for faster inference (PyTorch 2.0+)"""
        if not hasattr(torch, "compile"):
            return False

        try:
            self.pipe.unet = torch.compile(self.pipe.unet, mode="reduce-overhead")
            self.optimizations_applied.append("torch_compile")
            return True
        except Exception:
            return False

    def set_scheduler(self, scheduler_name: str = "DPM++"):
        """Set optimal scheduler for fast inference"""
        from diffusers import (
            DPMSolverMultistepScheduler,
            EulerDiscreteScheduler,
            EulerAncestralDiscreteScheduler,
            LMSDiscreteScheduler
        )

        schedulers = {
            "DPM++": DPMSolverMultistepScheduler,
            "Euler": EulerDiscreteScheduler,
            "EulerA": EulerAncestralDiscreteScheduler,
            "LMS": LMSDiscreteScheduler,
        }

        if scheduler_name in schedulers:
            self.pipe.scheduler = schedulers[scheduler_name].from_config(
                self.pipe.scheduler.config
            )
            self.optimizations_applied.append(f"scheduler_{scheduler_name}")
            return True
        return False

    def apply_all_optimizations(self, aggressive: bool = False) -> Dict[str, bool]:
        """Apply all available optimizations"""
        results = {}

        # Memory optimizations
        results["attention_slicing"] = self.enable_attention_slicing()
        results["vae_slicing"] = self.enable_vae_slicing()

        # Try xformers
        results["xformers"] = self.enable_memory_efficient_attention()

        # Set fast scheduler
        results["scheduler"] = self.set_scheduler("DPM++")

        if aggressive:
            results["cpu_offload"] = self.enable_model_cpu_offload()
            results["torch_compile"] = self.compile_model()

        return results

    def get_optimization_report(self) -> Dict[str, Any]:
        """Get report of applied optimizations"""
        return {
            "device": self.device,
            "cuda_available": torch.cuda.is_available(),
            "optimizations": self.optimizations_applied,
            "total_optimizations": len(self.optimizations_applied)
        }


@contextmanager
def inference_mode():
    """Context manager for optimized inference"""
    with torch.inference_mode():
        with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
            yield


class InferenceBenchmark:
    """Benchmark inference performance"""

    def __init__(self, pipe):
        self.pipe = pipe
        self.results = []

    def run_benchmark(
        self,
        num_runs: int = 5,
        steps: int = 20,
        warmup: int = 1
    ) -> Dict[str, float]:
        """Run inference benchmark"""

        # Warmup
        for _ in range(warmup):
            with inference_mode():
                self.pipe(
                    "test",
                    num_inference_steps=steps,
                    output_type="latent"
                )

        # Benchmark runs
        times = []
        for i in range(num_runs):
            torch.cuda.synchronize() if torch.cuda.is_available() else None
            start = time.perf_counter()

            with inference_mode():
                self.pipe(
                    "pixel art sprite, test",
                    num_inference_steps=steps,
                    output_type="latent"
                )

            torch.cuda.synchronize() if torch.cuda.is_available() else None
            end = time.perf_counter()
            times.append(end - start)

        return {
            "avg_time": sum(times) / len(times),
            "min_time": min(times),
            "max_time": max(times),
            "steps_per_second": steps / (sum(times) / len(times)),
            "num_runs": num_runs,
            "steps": steps
        }


def get_optimal_batch_size(available_vram_gb: float) -> int:
    """Calculate optimal batch size based on available VRAM"""
    if available_vram_gb >= 12:
        return 4
    elif available_vram_gb >= 8:
        return 2
    elif available_vram_gb >= 6:
        return 1
    else:
        return 1  # Use CPU offload for < 6GB


def get_optimal_resolution(available_vram_gb: float) -> int:
    """Calculate optimal resolution based on available VRAM"""
    if available_vram_gb >= 12:
        return 768
    elif available_vram_gb >= 8:
        return 640
    elif available_vram_gb >= 6:
        return 512
    else:
        return 384


def print_optimization_tips():
    """Print optimization tips for users"""
    tips = """
    === INFERENCE OPTIMIZATION TIPS ===

    1. Use DPM++ scheduler - fastest for pixel art
    2. Reduce inference steps (20-30 is usually enough)
    3. Enable attention slicing for lower VRAM
    4. Use float16 precision for 2x speedup
    5. Install xformers for additional speedup
    6. Use smaller resolution then upscale with nearest neighbor
    7. Compile model with torch.compile (PyTorch 2.0+)

    For RTX 4050 (6GB):
    - Resolution: 512x512
    - Batch size: 1
    - Steps: 25-30
    - Enable attention slicing
    """
    print(tips)


if __name__ == "__main__":
    print_optimization_tips()
