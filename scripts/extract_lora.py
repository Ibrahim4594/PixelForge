"""
Extract LoRA weights from accelerate checkpoint
"""

import torch
from pathlib import Path
from safetensors.torch import load_file, save_file
import json
import shutil


def extract_lora_from_checkpoint(checkpoint_path: str, output_path: str = None):
    """
    Extract LoRA weights from an accelerate checkpoint
    """
    checkpoint_path = Path(checkpoint_path)

    if output_path is None:
        output_path = checkpoint_path.parent / "pixelforge-lora"
    output_path = Path(output_path)
    output_path.mkdir(parents=True, exist_ok=True)

    print(f"Extracting LoRA from: {checkpoint_path}")
    print(f"Output to: {output_path}")

    # Find the model file in the checkpoint
    model_file = checkpoint_path / "pytorch_model.bin"
    safetensors_file = checkpoint_path / "model.safetensors"

    if safetensors_file.exists():
        print("Loading from safetensors...")
        state_dict = load_file(safetensors_file)
    elif model_file.exists():
        print("Loading from pytorch_model.bin...")
        state_dict = torch.load(model_file, map_location="cpu")
    else:
        # Check for sharded files
        shard_files = list(checkpoint_path.glob("model_*.safetensors"))
        if shard_files:
            print(f"Loading from {len(shard_files)} sharded files...")
            state_dict = {}
            for shard in shard_files:
                state_dict.update(load_file(shard))
        else:
            raise FileNotFoundError(f"No model files found in {checkpoint_path}")

    # Filter to only LoRA weights
    lora_state_dict = {}
    for key, value in state_dict.items():
        if "lora_" in key or "lora." in key:
            lora_state_dict[key] = value

    print(f"Found {len(lora_state_dict)} LoRA parameters")

    if len(lora_state_dict) == 0:
        print("WARNING: No LoRA weights found! The checkpoint may not contain trained LoRA.")
        print("Available keys:", list(state_dict.keys())[:10], "...")
        return None

    # Save LoRA weights
    output_file = output_path / "adapter_model.safetensors"
    save_file(lora_state_dict, output_file)
    print(f"Saved LoRA weights to: {output_file}")

    # Create adapter_config.json
    config = {
        "base_model_name_or_path": "runwayml/stable-diffusion-v1-5",
        "bias": "none",
        "fan_in_fan_out": False,
        "inference_mode": True,
        "init_lora_weights": "gaussian",
        "lora_alpha": 4,
        "lora_dropout": 0.0,
        "modules_to_save": None,
        "peft_type": "LORA",
        "r": 4,
        "revision": None,
        "target_modules": ["to_k", "to_q", "to_v", "to_out.0"],
        "task_type": None
    }

    config_file = output_path / "adapter_config.json"
    with open(config_file, "w") as f:
        json.dump(config, f, indent=2)
    print(f"Saved config to: {config_file}")

    print("\nDone! LoRA weights extracted successfully.")
    print(f"You can now use them with: python scripts/generate.py 'your prompt'")

    return output_path


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=str, help="Path to checkpoint directory")
    parser.add_argument("--output", "-o", type=str, help="Output path for LoRA weights")

    args = parser.parse_args()

    extract_lora_from_checkpoint(args.checkpoint, args.output)
