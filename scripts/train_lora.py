"""
PixelForge - LoRA Fine-tuning Script
Fine-tune Stable Diffusion with LoRA for pixel art generation
Optimized for 6GB VRAM (RTX 4050)
"""

import os

# Set HuggingFace cache to D drive
os.environ['HF_HOME'] = 'D:\\huggingface_cache'
os.environ['TRANSFORMERS_CACHE'] = 'D:\\huggingface_cache'

import json
import torch
from pathlib import Path
from PIL import Image
from tqdm import tqdm

from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from diffusers import (
    StableDiffusionPipeline,
    AutoencoderKL,
    UNet2DConditionModel,
    DDPMScheduler,
)
from diffusers.optimization import get_scheduler
from transformers import CLIPTextModel, CLIPTokenizer
from peft import LoraConfig, get_peft_model
from accelerate import Accelerator
from accelerate.utils import ProjectConfiguration


class PixelArtDataset(Dataset):
    """Dataset for pixel art sprites with captions"""

    def __init__(self, data_dir: str, tokenizer, resolution: int = 512):
        self.data_dir = Path(data_dir)
        self.tokenizer = tokenizer
        self.resolution = resolution

        # Load metadata
        metadata_path = self.data_dir / "metadata.jsonl"
        self.samples = []

        with open(metadata_path, 'r', encoding='utf-8') as f:
            for line in f:
                self.samples.append(json.loads(line))

        # Image transforms
        self.transforms = transforms.Compose([
            transforms.Resize(resolution, interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.CenterCrop(resolution),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),
        ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]

        # Load image
        img_path = self.data_dir / sample["file_name"]
        image = Image.open(img_path).convert("RGB")
        image = self.transforms(image)

        # Tokenize caption
        caption = sample["text"]
        tokens = self.tokenizer(
            caption,
            max_length=self.tokenizer.model_max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

        return {
            "pixel_values": image,
            "input_ids": tokens.input_ids.squeeze(0),
        }


def train_lora(
    pretrained_model: str = "runwayml/stable-diffusion-v1-5",
    data_dir: str = None,
    output_dir: str = None,
    num_epochs: int = 100,
    batch_size: int = 1,  # Small batch for 6GB VRAM
    learning_rate: float = 1e-4,
    lora_rank: int = 4,
    lora_alpha: int = 4,
    gradient_accumulation_steps: int = 4,
    save_steps: int = 0,  # 0 = only save at end (saves disk space)
    resume_from: str = None,  # Path to checkpoint to resume from
    mixed_precision: str = "fp16",
    seed: int = 42,
):
    """
    Train LoRA on pixel art dataset
    """
    # Setup paths
    if data_dir is None:
        data_dir = Path(__file__).parent.parent / "data" / "processed"
    if output_dir is None:
        output_dir = Path(__file__).parent.parent / "models"

    data_dir = Path(data_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("PixelForge - LoRA Training")
    print("=" * 60)
    print(f"Base model: {pretrained_model}")
    print(f"Data dir: {data_dir}")
    print(f"Output dir: {output_dir}")
    print(f"Epochs: {num_epochs}")
    print(f"Batch size: {batch_size}")
    print(f"Learning rate: {learning_rate}")
    print(f"LoRA rank: {lora_rank}")
    print(f"Mixed precision: {mixed_precision}")
    print("=" * 60)

    # Setup accelerator
    accelerator_config = ProjectConfiguration(
        project_dir=str(output_dir),
        logging_dir=str(output_dir / "logs"),
    )
    accelerator = Accelerator(
        gradient_accumulation_steps=gradient_accumulation_steps,
        mixed_precision=mixed_precision,
        project_config=accelerator_config,
    )

    # Set seed for reproducibility
    torch.manual_seed(seed)

    # Load tokenizer and models
    print("\nLoading models...")
    tokenizer = CLIPTokenizer.from_pretrained(pretrained_model, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(pretrained_model, subfolder="text_encoder")
    vae = AutoencoderKL.from_pretrained(pretrained_model, subfolder="vae")
    unet = UNet2DConditionModel.from_pretrained(pretrained_model, subfolder="unet")
    noise_scheduler = DDPMScheduler.from_pretrained(pretrained_model, subfolder="scheduler")

    # Freeze VAE and text encoder
    vae.requires_grad_(False)
    text_encoder.requires_grad_(False)

    # Setup LoRA config
    lora_config = LoraConfig(
        r=lora_rank,
        lora_alpha=lora_alpha,
        init_lora_weights="gaussian",
        target_modules=["to_k", "to_q", "to_v", "to_out.0"],
    )

    # Apply LoRA to UNet
    print("Applying LoRA to UNet...")
    unet = get_peft_model(unet, lora_config)
    unet.print_trainable_parameters()

    # Enable gradient checkpointing for memory efficiency
    unet.enable_gradient_checkpointing()

    # Move models to device
    vae.to(accelerator.device, dtype=torch.float16)
    text_encoder.to(accelerator.device, dtype=torch.float16)

    # Create dataset and dataloader
    print("\nLoading dataset...")
    dataset = PixelArtDataset(data_dir, tokenizer)
    print(f"Dataset size: {len(dataset)} images")

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,  # Windows compatibility
    )

    # Setup optimizer
    optimizer = torch.optim.AdamW(
        unet.parameters(),
        lr=learning_rate,
        betas=(0.9, 0.999),
        weight_decay=1e-2,
        eps=1e-8,
    )

    # Setup learning rate scheduler
    lr_scheduler = get_scheduler(
        "cosine",
        optimizer=optimizer,
        num_warmup_steps=100,
        num_training_steps=num_epochs * len(dataloader),
    )

    # Prepare for training
    unet, optimizer, dataloader, lr_scheduler = accelerator.prepare(
        unet, optimizer, dataloader, lr_scheduler
    )

    # Training loop
    print("\n" + "=" * 60)
    print("Starting training...")
    print("=" * 60)

    global_step = 0
    progress_bar = tqdm(range(num_epochs * len(dataloader)), desc="Training")

    for epoch in range(num_epochs):
        unet.train()
        epoch_loss = 0

        for step, batch in enumerate(dataloader):
            with accelerator.accumulate(unet):
                # Convert images to latent space
                with torch.no_grad():
                    latents = vae.encode(
                        batch["pixel_values"].to(dtype=torch.float16)
                    ).latent_dist.sample()
                    latents = latents * vae.config.scaling_factor

                # Sample noise
                noise = torch.randn_like(latents)
                batch_size = latents.shape[0]

                # Sample timesteps
                timesteps = torch.randint(
                    0,
                    noise_scheduler.config.num_train_timesteps,
                    (batch_size,),
                    device=latents.device,
                ).long()

                # Add noise to latents
                noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)

                # Get text embeddings
                with torch.no_grad():
                    encoder_hidden_states = text_encoder(
                        batch["input_ids"]
                    )[0].to(dtype=torch.float16)

                # Predict noise
                noise_pred = unet(
                    noisy_latents.to(dtype=torch.float32),
                    timesteps,
                    encoder_hidden_states.to(dtype=torch.float32),
                ).sample

                # Calculate loss
                loss = torch.nn.functional.mse_loss(
                    noise_pred.float(), noise.float(), reduction="mean"
                )

                # Backprop
                accelerator.backward(loss)
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()

            epoch_loss += loss.detach().item()
            global_step += 1

            # Update progress
            progress_bar.update(1)
            progress_bar.set_postfix({
                "epoch": epoch + 1,
                "loss": f"{loss.item():.4f}",
                "lr": f"{lr_scheduler.get_last_lr()[0]:.2e}",
            })

            # Save checkpoint (only if save_steps > 0)
            if save_steps > 0 and global_step % save_steps == 0:
                save_path = output_dir / f"checkpoint-{global_step}"
                accelerator.save_state(str(save_path))
                print(f"\nSaved checkpoint at step {global_step}")

        # Log epoch stats
        avg_loss = epoch_loss / len(dataloader)
        print(f"\nEpoch {epoch + 1}/{num_epochs} - Average Loss: {avg_loss:.4f}")

    # Save final model
    print("\n" + "=" * 60)
    print("Training complete! Saving final model...")
    print("=" * 60)

    # Unwrap and save LoRA weights
    unwrapped_unet = accelerator.unwrap_model(unet)
    unwrapped_unet.save_pretrained(output_dir / "pixelforge-lora")

    # Save training config
    config = {
        "pretrained_model": pretrained_model,
        "lora_rank": lora_rank,
        "lora_alpha": lora_alpha,
        "num_epochs": num_epochs,
        "learning_rate": learning_rate,
        "batch_size": batch_size,
        "dataset_size": len(dataset),
    }
    with open(output_dir / "training_config.json", 'w') as f:
        json.dump(config, f, indent=2)

    print(f"\nLoRA weights saved to: {output_dir / 'pixelforge-lora'}")
    print("\nDone! Your pixel art generator is ready!")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train LoRA for pixel art generation")
    parser.add_argument("--epochs", type=int, default=100, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=1, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--lora-rank", type=int, default=4, help="LoRA rank")

    args = parser.parse_args()

    train_lora(
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        lora_rank=args.lora_rank,
    )
