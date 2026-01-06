"""
PixelForge - Sample Dataset Downloader
Downloads pixel art samples for training
"""

import os

# Set HuggingFace cache to D drive
os.environ['HF_HOME'] = 'D:\\huggingface_cache'
os.environ['TRANSFORMERS_CACHE'] = 'D:\\huggingface_cache'

import requests
from pathlib import Path
from tqdm import tqdm
from PIL import Image
import io


# Sample pixel art sprites URLs (public domain / CC0 sources)
# These are placeholder examples - in production, use proper dataset sources
SAMPLE_SPRITES = {
    # Character types
    "warrior_knight": "A warrior knight character with sword and shield",
    "mage_wizard": "A mage wizard character with magical staff",
    "archer_ranger": "An archer ranger character with bow and arrows",
    "rogue_thief": "A rogue thief character with daggers",
    "healer_cleric": "A healer cleric character with holy magic",

    # Enemies
    "slime_monster": "A green slime monster enemy",
    "skeleton_undead": "A skeleton undead enemy with bones",
    "goblin_creature": "A goblin creature enemy with club",
    "dragon_boss": "A dragon boss enemy with wings",
    "ghost_spirit": "A ghost spirit enemy floating",

    # Items
    "sword_weapon": "A sword weapon item",
    "potion_health": "A health potion item red bottle",
    "shield_armor": "A shield armor item",
    "treasure_chest": "A treasure chest item with gold",
    "key_golden": "A golden key item",

    # Environment
    "tree_forest": "A forest tree environment tile",
    "rock_stone": "A rock stone environment tile",
    "grass_ground": "A grass ground environment tile",
    "water_tile": "A water tile environment",
    "lava_tile": "A lava tile environment fire",
}


def create_placeholder_sprites(output_dir: Path, captions_dir: Path):
    """
    Create placeholder dataset structure with captions.
    User will need to add actual images.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    captions_dir.mkdir(parents=True, exist_ok=True)

    print("Creating dataset structure with captions...")
    print("=" * 50)

    for idx, (name, description) in enumerate(SAMPLE_SPRITES.items()):
        # Create caption file
        caption = f"pixel art sprite of {description}, pixel art style, game sprite, 16-bit, retro gaming aesthetic"
        caption_path = captions_dir / f"sprite_{idx:04d}.txt"

        with open(caption_path, 'w', encoding='utf-8') as f:
            f.write(caption)

        print(f"Created caption for: {name}")

    print("=" * 50)
    print(f"\nCreated {len(SAMPLE_SPRITES)} caption templates")
    print(f"\nNow you need to add matching pixel art images to:")
    print(f"  {output_dir}")
    print(f"\nName them: sprite_0000.png, sprite_0001.png, etc.")
    print(f"\nOr add any images to data/raw/ and run prepare_dataset.py")


def download_from_huggingface():
    """
    Download pixel art dataset from HuggingFace
    """
    from datasets import load_dataset

    output_dir = Path(__file__).parent.parent / "data" / "raw"
    output_dir.mkdir(parents=True, exist_ok=True)
    captions_dir = Path(__file__).parent.parent / "data" / "captions"
    captions_dir.mkdir(parents=True, exist_ok=True)

    # List of datasets to try (in order of preference)
    datasets_to_try = [
        ("lambdalabs/naruto-blip-captions", "train[:150]", "image", "text"),
        ("lambdalabs/pokemon-blip-captions", "train[:150]", "image", "text"),
    ]

    for dataset_name, split, img_col, cap_col in datasets_to_try:
        try:
            print(f"Trying dataset: {dataset_name}")
            print("This may take a few minutes...")

            dataset = load_dataset(dataset_name, split=split, trust_remote_code=True)

            print(f"Success! Saving images to {output_dir}")

            for idx, sample in enumerate(tqdm(dataset, desc="Saving images")):
                if img_col in sample:
                    img = sample[img_col]
                    img.save(output_dir / f"sprite_{idx:04d}.png")

                    # Save caption
                    caption = sample.get(cap_col, f"anime style character sprite")
                    # Make it more pixel-art focused for training
                    caption = f"pixel art game sprite, {caption}, 16-bit retro gaming style"
                    with open(captions_dir / f"sprite_{idx:04d}.txt", 'w', encoding='utf-8') as f:
                        f.write(caption)

            print(f"\nDownloaded {len(dataset)} images from {dataset_name}!")
            return True

        except Exception as e:
            print(f"Failed to load {dataset_name}: {e}")
            continue

    print("Could not download from any HuggingFace dataset")
    print("Falling back to creating placeholder structure...")
    return False


def main():
    base_dir = Path(__file__).parent.parent
    raw_dir = base_dir / "data" / "raw"
    processed_dir = base_dir / "data" / "processed"
    captions_dir = base_dir / "data" / "captions"

    print("=" * 50)
    print("PixelForge - Dataset Downloader")
    print("=" * 50)

    # Try to download from HuggingFace first
    success = download_from_huggingface()

    if not success:
        # Create placeholder structure
        create_placeholder_sprites(processed_dir, captions_dir)

    print("\n" + "=" * 50)
    print("Next steps:")
    print("1. Add more pixel art sprites to data/raw/")
    print("2. Run: python scripts/prepare_dataset.py")
    print("3. Check data/processed/ for training-ready images")
    print("=" * 50)


if __name__ == "__main__":
    main()
