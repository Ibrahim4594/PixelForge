"""
PixelForge - Dataset Preparation Script
Prepares pixel art images for LoRA fine-tuning
"""

import os
import json
from pathlib import Path
from PIL import Image
from tqdm import tqdm
import shutil


class DatasetPreparer:
    def __init__(self, raw_dir: str, processed_dir: str, captions_dir: str, target_size: int = 512):
        self.raw_dir = Path(raw_dir)
        self.processed_dir = Path(processed_dir)
        self.captions_dir = Path(captions_dir)
        self.target_size = target_size

        # Create directories if they don't exist
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        self.captions_dir.mkdir(parents=True, exist_ok=True)

    def process_image(self, image_path: Path, output_name: str) -> bool:
        """Process a single image: resize and save"""
        try:
            img = Image.open(image_path)

            # Convert to RGB if needed (handle RGBA, P mode, etc.)
            if img.mode in ('RGBA', 'P'):
                # Create white background for transparency
                background = Image.new('RGB', img.size, (255, 255, 255))
                if img.mode == 'P':
                    img = img.convert('RGBA')
                background.paste(img, mask=img.split()[-1] if img.mode == 'RGBA' else None)
                img = background
            elif img.mode != 'RGB':
                img = img.convert('RGB')

            # Resize using nearest neighbor to preserve pixel art crispness
            # First, scale up to maintain pixel art look, then resize
            scale_factor = max(1, self.target_size // max(img.size))
            if scale_factor > 1:
                new_size = (img.size[0] * scale_factor, img.size[1] * scale_factor)
                img = img.resize(new_size, Image.NEAREST)

            # Center crop or pad to target size
            img = self._resize_and_pad(img)

            # Save processed image
            output_path = self.processed_dir / f"{output_name}.png"
            img.save(output_path, "PNG")
            return True

        except Exception as e:
            print(f"Error processing {image_path}: {e}")
            return False

    def _resize_and_pad(self, img: Image.Image) -> Image.Image:
        """Resize and pad image to target size while maintaining aspect ratio"""
        # Calculate scaling factor
        ratio = min(self.target_size / img.size[0], self.target_size / img.size[1])
        new_size = (int(img.size[0] * ratio), int(img.size[1] * ratio))

        # Resize using nearest neighbor for pixel art
        img = img.resize(new_size, Image.NEAREST)

        # Create new image with padding
        new_img = Image.new('RGB', (self.target_size, self.target_size), (255, 255, 255))

        # Paste centered
        paste_x = (self.target_size - new_size[0]) // 2
        paste_y = (self.target_size - new_size[1]) // 2
        new_img.paste(img, (paste_x, paste_y))

        return new_img

    def create_caption(self, image_name: str, caption: str):
        """Create a caption file for an image"""
        caption_path = self.captions_dir / f"{image_name}.txt"
        with open(caption_path, 'w', encoding='utf-8') as f:
            f.write(caption)

    def process_directory(self, auto_caption_prefix: str = "pixel art sprite of"):
        """Process all images in raw directory"""
        image_extensions = {'.png', '.jpg', '.jpeg', '.gif', '.bmp', '.webp'}

        images = [f for f in self.raw_dir.iterdir()
                  if f.is_file() and f.suffix.lower() in image_extensions]

        print(f"Found {len(images)} images to process")

        processed_count = 0
        for idx, img_path in enumerate(tqdm(images, desc="Processing images")):
            output_name = f"sprite_{idx:04d}"

            if self.process_image(img_path, output_name):
                # Create auto-caption based on filename
                clean_name = img_path.stem.replace('_', ' ').replace('-', ' ')
                caption = f"{auto_caption_prefix} {clean_name}, pixel art style, game sprite, retro gaming"
                self.create_caption(output_name, caption)
                processed_count += 1

        print(f"Successfully processed {processed_count}/{len(images)} images")
        return processed_count

    def create_metadata_json(self):
        """Create metadata.jsonl for HuggingFace datasets format"""
        metadata = []

        processed_images = list(self.processed_dir.glob("*.png"))

        for img_path in processed_images:
            caption_path = self.captions_dir / f"{img_path.stem}.txt"
            if caption_path.exists():
                with open(caption_path, 'r', encoding='utf-8') as f:
                    caption = f.read().strip()

                metadata.append({
                    "file_name": img_path.name,
                    "text": caption
                })

        # Save as JSONL
        metadata_path = self.processed_dir / "metadata.jsonl"
        with open(metadata_path, 'w', encoding='utf-8') as f:
            for item in metadata:
                f.write(json.dumps(item) + '\n')

        print(f"Created metadata.jsonl with {len(metadata)} entries")
        return metadata_path


def main():
    # Setup paths
    base_dir = Path(__file__).parent.parent
    raw_dir = base_dir / "data" / "raw"
    processed_dir = base_dir / "data" / "processed"
    captions_dir = base_dir / "data" / "captions"

    # Initialize preparer
    preparer = DatasetPreparer(
        raw_dir=str(raw_dir),
        processed_dir=str(processed_dir),
        captions_dir=str(captions_dir),
        target_size=512
    )

    # Check if raw directory has images
    if not raw_dir.exists() or not any(raw_dir.iterdir()):
        print("=" * 50)
        print("No images found in data/raw/")
        print("Please add your pixel art sprites to:")
        print(f"  {raw_dir}")
        print("=" * 50)
        return

    # Process images
    preparer.process_directory()

    # Create metadata
    preparer.create_metadata_json()

    print("\nDataset preparation complete!")
    print(f"Processed images: {processed_dir}")
    print(f"Captions: {captions_dir}")


if __name__ == "__main__":
    main()
