"""
PixelForge - Training Monitor
Real-time monitoring for LoRA training
"""

import os
os.environ['HF_HOME'] = 'D:\\huggingface_cache'

import json
import time
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import List, Dict, Optional, Callable
from datetime import datetime, timedelta
import torch


@dataclass
class TrainingMetrics:
    """Training metrics snapshot"""
    step: int
    epoch: int
    loss: float
    learning_rate: float
    timestamp: str
    gpu_memory_mb: Optional[float] = None
    samples_per_second: Optional[float] = None


class TrainingMonitor:
    """Monitor training progress and collect metrics"""

    def __init__(self, log_dir: str = None):
        self.metrics: List[TrainingMetrics] = []
        self.start_time = None
        self.log_dir = Path(log_dir) if log_dir else None

        if self.log_dir:
            self.log_dir.mkdir(parents=True, exist_ok=True)

    def start(self):
        """Start monitoring"""
        self.start_time = time.time()
        self.metrics = []

    def log_step(
        self,
        step: int,
        epoch: int,
        loss: float,
        learning_rate: float,
        extra_metrics: Dict = None
    ):
        """Log a training step"""
        gpu_memory = None
        if torch.cuda.is_available():
            gpu_memory = torch.cuda.memory_allocated() / 1e6

        samples_per_sec = None
        if self.start_time and len(self.metrics) > 0:
            elapsed = time.time() - self.start_time
            samples_per_sec = step / elapsed if elapsed > 0 else 0

        metric = TrainingMetrics(
            step=step,
            epoch=epoch,
            loss=loss,
            learning_rate=learning_rate,
            timestamp=datetime.now().isoformat(),
            gpu_memory_mb=gpu_memory,
            samples_per_second=samples_per_sec
        )

        self.metrics.append(metric)

        # Auto-save periodically
        if self.log_dir and step % 100 == 0:
            self.save_metrics()

    def get_current_stats(self) -> Dict:
        """Get current training statistics"""
        if not self.metrics:
            return {"status": "No data yet"}

        recent = self.metrics[-1]
        all_losses = [m.loss for m in self.metrics]

        elapsed = time.time() - self.start_time if self.start_time else 0

        return {
            "current_step": recent.step,
            "current_epoch": recent.epoch,
            "current_loss": round(recent.loss, 4),
            "min_loss": round(min(all_losses), 4),
            "avg_loss": round(sum(all_losses) / len(all_losses), 4),
            "elapsed_time": str(timedelta(seconds=int(elapsed))),
            "gpu_memory_mb": recent.gpu_memory_mb,
            "samples_per_second": round(recent.samples_per_second, 2) if recent.samples_per_second else None
        }

    def get_loss_history(self, window: int = None) -> List[float]:
        """Get loss history, optionally smoothed"""
        losses = [m.loss for m in self.metrics]

        if window and len(losses) >= window:
            # Moving average
            smoothed = []
            for i in range(len(losses) - window + 1):
                avg = sum(losses[i:i+window]) / window
                smoothed.append(avg)
            return smoothed

        return losses

    def estimate_remaining_time(self, total_steps: int) -> Optional[str]:
        """Estimate remaining training time"""
        if not self.metrics or not self.start_time:
            return None

        elapsed = time.time() - self.start_time
        current_step = self.metrics[-1].step

        if current_step == 0:
            return None

        time_per_step = elapsed / current_step
        remaining_steps = total_steps - current_step
        remaining_seconds = time_per_step * remaining_steps

        return str(timedelta(seconds=int(remaining_seconds)))

    def save_metrics(self, filename: str = "training_metrics.json"):
        """Save metrics to JSON file"""
        if not self.log_dir:
            return

        filepath = self.log_dir / filename
        data = {
            "start_time": datetime.fromtimestamp(self.start_time).isoformat() if self.start_time else None,
            "total_steps": len(self.metrics),
            "stats": self.get_current_stats(),
            "metrics": [asdict(m) for m in self.metrics]
        }

        with open(filepath, "w") as f:
            json.dump(data, f, indent=2)

    def print_progress(self, total_steps: int = None):
        """Print current progress"""
        stats = self.get_current_stats()

        print(f"\n{'='*50}")
        print(f"TRAINING PROGRESS")
        print(f"{'='*50}")
        print(f"Step: {stats.get('current_step', 'N/A')}")
        print(f"Epoch: {stats.get('current_epoch', 'N/A')}")
        print(f"Loss: {stats.get('current_loss', 'N/A')}")
        print(f"Min Loss: {stats.get('min_loss', 'N/A')}")
        print(f"Elapsed: {stats.get('elapsed_time', 'N/A')}")

        if total_steps:
            remaining = self.estimate_remaining_time(total_steps)
            if remaining:
                print(f"Est. Remaining: {remaining}")

        if stats.get('gpu_memory_mb'):
            print(f"GPU Memory: {stats['gpu_memory_mb']:.0f} MB")

        print(f"{'='*50}\n")


class EarlyStopping:
    """Early stopping handler"""

    def __init__(
        self,
        patience: int = 10,
        min_delta: float = 0.001,
        mode: str = "min"
    ):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_value = None
        self.should_stop = False

    def __call__(self, value: float) -> bool:
        """Check if training should stop"""
        if self.best_value is None:
            self.best_value = value
            return False

        if self.mode == "min":
            improved = value < self.best_value - self.min_delta
        else:
            improved = value > self.best_value + self.min_delta

        if improved:
            self.best_value = value
            self.counter = 0
        else:
            self.counter += 1

        if self.counter >= self.patience:
            self.should_stop = True
            return True

        return False


class LearningRateScheduler:
    """Custom learning rate scheduling"""

    @staticmethod
    def warmup_linear(
        current_step: int,
        warmup_steps: int,
        initial_lr: float,
        target_lr: float
    ) -> float:
        """Linear warmup schedule"""
        if current_step < warmup_steps:
            return initial_lr + (target_lr - initial_lr) * (current_step / warmup_steps)
        return target_lr

    @staticmethod
    def cosine_decay(
        current_step: int,
        total_steps: int,
        initial_lr: float,
        min_lr: float = 0
    ) -> float:
        """Cosine annealing schedule"""
        import math
        progress = current_step / total_steps
        return min_lr + (initial_lr - min_lr) * 0.5 * (1 + math.cos(math.pi * progress))


def create_training_callback(monitor: TrainingMonitor) -> Callable:
    """Create a callback function for training loops"""
    def callback(step: int, epoch: int, loss: float, lr: float):
        monitor.log_step(step, epoch, loss, lr)
        if step % 50 == 0:
            monitor.print_progress()
    return callback


if __name__ == "__main__":
    # Demo
    monitor = TrainingMonitor("./logs")
    monitor.start()

    # Simulate training
    for step in range(1, 101):
        loss = 1.0 / (step + 1) + 0.1
        monitor.log_step(step, step // 10, loss, 1e-4)

    monitor.print_progress(total_steps=1000)
    print(f"Stats: {monitor.get_current_stats()}")
