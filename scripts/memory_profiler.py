"""
PixelForge - Memory Profiler
Monitor and optimize GPU memory usage
"""

import os
os.environ['HF_HOME'] = 'D:\\huggingface_cache'

import torch
from typing import Dict, List, Optional, Callable
from dataclasses import dataclass
from datetime import datetime
import json


@dataclass
class MemorySnapshot:
    """Snapshot of memory state"""
    timestamp: str
    label: str
    allocated_mb: float
    cached_mb: float
    free_mb: float
    total_mb: float


class GPUMemoryProfiler:
    """Profile GPU memory usage during operations"""

    def __init__(self):
        self.snapshots: List[MemorySnapshot] = []
        self.peak_allocated: float = 0
        self.device = None

        if torch.cuda.is_available():
            self.device = torch.cuda.current_device()

    def is_available(self) -> bool:
        """Check if GPU profiling is available"""
        return self.device is not None

    def get_memory_info(self) -> Dict[str, float]:
        """Get current GPU memory info in MB"""
        if not self.is_available():
            return {"error": "CUDA not available"}

        allocated = torch.cuda.memory_allocated(self.device) / 1e6
        cached = torch.cuda.memory_reserved(self.device) / 1e6
        total = torch.cuda.get_device_properties(self.device).total_memory / 1e6
        free = total - allocated

        return {
            "allocated_mb": round(allocated, 2),
            "cached_mb": round(cached, 2),
            "free_mb": round(free, 2),
            "total_mb": round(total, 2),
            "utilization_percent": round((allocated / total) * 100, 1)
        }

    def take_snapshot(self, label: str) -> Optional[MemorySnapshot]:
        """Take a memory snapshot with label"""
        if not self.is_available():
            return None

        info = self.get_memory_info()
        snapshot = MemorySnapshot(
            timestamp=datetime.now().isoformat(),
            label=label,
            allocated_mb=info["allocated_mb"],
            cached_mb=info["cached_mb"],
            free_mb=info["free_mb"],
            total_mb=info["total_mb"]
        )

        self.snapshots.append(snapshot)

        # Track peak
        if info["allocated_mb"] > self.peak_allocated:
            self.peak_allocated = info["allocated_mb"]

        return snapshot

    def clear_cache(self) -> Dict[str, float]:
        """Clear GPU cache and return freed memory"""
        if not self.is_available():
            return {}

        before = self.get_memory_info()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        after = self.get_memory_info()

        return {
            "before_mb": before["allocated_mb"],
            "after_mb": after["allocated_mb"],
            "freed_mb": round(before["cached_mb"] - after["cached_mb"], 2)
        }

    def profile_function(self, func: Callable, label: str = "function") -> Dict:
        """Profile memory usage of a function"""
        self.clear_cache()
        self.take_snapshot(f"{label}_before")

        try:
            result = func()
        except Exception as e:
            self.take_snapshot(f"{label}_error")
            raise e

        self.take_snapshot(f"{label}_after")

        before = self.snapshots[-2]
        after = self.snapshots[-1]

        return {
            "label": label,
            "memory_used_mb": round(after.allocated_mb - before.allocated_mb, 2),
            "before_mb": before.allocated_mb,
            "after_mb": after.allocated_mb,
            "result": result
        }

    def get_report(self) -> Dict:
        """Get full profiling report"""
        if not self.snapshots:
            return {"error": "No snapshots taken"}

        return {
            "device": torch.cuda.get_device_name(self.device) if self.is_available() else "N/A",
            "peak_allocated_mb": round(self.peak_allocated, 2),
            "current": self.get_memory_info(),
            "num_snapshots": len(self.snapshots),
            "snapshots": [
                {
                    "label": s.label,
                    "allocated_mb": s.allocated_mb,
                    "timestamp": s.timestamp
                }
                for s in self.snapshots
            ]
        }

    def save_report(self, filepath: str):
        """Save profiling report to JSON"""
        report = self.get_report()
        with open(filepath, "w") as f:
            json.dump(report, f, indent=2)
        print(f"Report saved to: {filepath}")

    def reset(self):
        """Reset profiler state"""
        self.snapshots = []
        self.peak_allocated = 0


def estimate_model_memory(model: torch.nn.Module) -> Dict[str, float]:
    """Estimate memory usage of a model"""
    param_size = 0
    buffer_size = 0

    for param in model.parameters():
        param_size += param.nelement() * param.element_size()

    for buffer in model.buffers():
        buffer_size += buffer.nelement() * buffer.element_size()

    total_size = param_size + buffer_size

    return {
        "parameters_mb": round(param_size / 1e6, 2),
        "buffers_mb": round(buffer_size / 1e6, 2),
        "total_mb": round(total_size / 1e6, 2),
        "total_gb": round(total_size / 1e9, 3)
    }


def get_recommended_settings(vram_gb: float) -> Dict[str, any]:
    """Get recommended settings based on VRAM"""
    settings = {
        "vram_gb": vram_gb,
        "can_run": vram_gb >= 4
    }

    if vram_gb >= 12:
        settings.update({
            "resolution": 768,
            "batch_size": 4,
            "precision": "fp16",
            "attention_slicing": False,
            "cpu_offload": False
        })
    elif vram_gb >= 8:
        settings.update({
            "resolution": 640,
            "batch_size": 2,
            "precision": "fp16",
            "attention_slicing": True,
            "cpu_offload": False
        })
    elif vram_gb >= 6:
        settings.update({
            "resolution": 512,
            "batch_size": 1,
            "precision": "fp16",
            "attention_slicing": True,
            "cpu_offload": False
        })
    elif vram_gb >= 4:
        settings.update({
            "resolution": 384,
            "batch_size": 1,
            "precision": "fp16",
            "attention_slicing": True,
            "cpu_offload": True
        })
    else:
        settings.update({
            "resolution": 256,
            "batch_size": 1,
            "precision": "fp32",
            "attention_slicing": True,
            "cpu_offload": True,
            "warning": "Very low VRAM - expect slow performance"
        })

    return settings


def print_memory_status():
    """Print current GPU memory status"""
    if not torch.cuda.is_available():
        print("CUDA not available - using CPU")
        return

    device = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(device)

    print(f"\n=== GPU MEMORY STATUS ===")
    print(f"Device: {props.name}")
    print(f"Total VRAM: {props.total_memory / 1e9:.2f} GB")
    print(f"Allocated: {torch.cuda.memory_allocated(device) / 1e9:.2f} GB")
    print(f"Cached: {torch.cuda.memory_reserved(device) / 1e9:.2f} GB")
    print(f"Free: {(props.total_memory - torch.cuda.memory_allocated(device)) / 1e9:.2f} GB")

    # Recommendations
    vram_gb = props.total_memory / 1e9
    settings = get_recommended_settings(vram_gb)
    print(f"\n=== RECOMMENDED SETTINGS ===")
    print(f"Resolution: {settings['resolution']}x{settings['resolution']}")
    print(f"Batch size: {settings['batch_size']}")
    print(f"Precision: {settings['precision']}")
    print(f"Attention slicing: {settings['attention_slicing']}")


if __name__ == "__main__":
    print_memory_status()
