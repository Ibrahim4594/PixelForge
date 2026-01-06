"""
PixelForge - Download More Game Images
Downloads multiple datasets for better training
"""

import os

# Set HuggingFace cache to D drive
os.environ['HF_HOME'] = 'D:\\huggingface_cache'
os.environ['TRANSFORMERS_CACHE'] = 'D:\\huggingface_cache'

from pathlib import Path
from datasets import load_dataset
from tqdm import tqdm


def download_datasets():
    output_dir = Path(__file__).parent.parent / "data" / "raw"
    output_dir.mkdir(parents=True, exist_ok=True)

    captions_dir = Path(__file__).parent.parent / "data" / "captions"
    captions_dir.mkdir(parents=True, exist_ok=True)

    total_downloaded = 0

    # List of datasets to download
    datasets_to_try = [
        # Pokemon - great for game sprites
        {
            "name": "lambdalabs/pokemon-blip-captions",
            "split": "train",
            "img_col": "image",
            "cap_col": "text",
            "prefix": "pokemon",
            "limit": 800
        },
        # Naruto - anime game style
        {
            "name": "lambdalabs/naruto-blip-captions",
            "split": "train",
            "img_col": "image",
            "cap_col": "text",
            "prefix": "naruto",
            "limit": 800
        },
        # Minecraft skins - pixel art style
        {
            "name": "Norod78/minecraft-skins",
            "split": "train",
            "img_col": "image",
            "cap_col": "text",
            "prefix": "minecraft",
            "limit": 500
        },
        # Icons - game items
        {
            "name": "jxie/rpg-icons",
            "split": "train",
            "img_col": "image",
            "cap_col": "text",
            "prefix": "rpgicon",
            "limit": 500
        },
    ]

    for ds_config in datasets_to_try:
        try:
            print(f"\n{'='*50}")
            print(f"Downloading: {ds_config['name']}")
            print(f"{'='*50}")

            dataset = load_dataset(
                ds_config['name'],
                split=f"{ds_config['split']}[:{ds_config['limit']}]",
                trust_remote_code=True
            )

            print(f"Got {len(dataset)} images")

            for idx, sample in enumerate(tqdm(dataset, desc=f"Saving {ds_config['prefix']}")):
                img_col = ds_config['img_col']
                cap_col = ds_config['cap_col']

                if img_col in sample and sample[img_col] is not None:
                    img = sample[img_col]
                    filename = f"{ds_config['prefix']}_{idx:04d}"

                    # Save image
                    img.save(output_dir / f"{filename}.png")

                    # Save caption
                    caption = sample.get(cap_col, f"game sprite, {ds_config['prefix']} style")
                    if isinstance(caption, str):
                        caption = f"pixel art game sprite, {caption}, gaming style, sprite sheet"
                    else:
                        caption = f"pixel art game sprite, {ds_config['prefix']} character, gaming style"

                    with open(captions_dir / f"{filename}.txt", 'w', encoding='utf-8') as f:
                        f.write(caption)

                    total_downloaded += 1

            print(f"Downloaded {len(dataset)} from {ds_config['name']}")

        except Exception as e:
            print(f"Failed to download {ds_config['name']}: {e}")
            continue

    print(f"\n{'='*50}")
    print(f"TOTAL DOWNLOADED: {total_downloaded} images")
    print(f"{'='*50}")

    return total_downloaded


if __name__ == "__main__":
    download_datasets()
