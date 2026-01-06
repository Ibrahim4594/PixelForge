# PixelForge AI

**AI-Powered Pixel Art Game Sprite Generator**

Generate pixel art game sprites using fine-tuned Stable Diffusion with LoRA.

## Features

- Text-to-sprite generation
- Multiple pixel art styles (8-bit, 16-bit, modern, isometric)
- Fine-tuned on pixel art dataset
- Web interface with Gradio
- Optimized for consumer GPUs (6GB VRAM)

## Quick Start

### 1. Activate Environment

```bash
# Windows
.\venv\Scripts\activate

# Linux/Mac
source venv/bin/activate
```

### 2. Train the Model

```bash
python scripts/train_lora.py --epochs 100
```

Training options:
- `--epochs`: Number of training epochs (default: 100)
- `--batch-size`: Batch size (default: 1 for 6GB VRAM)
- `--lr`: Learning rate (default: 1e-4)
- `--lora-rank`: LoRA rank (default: 4)

### 3. Generate Sprites

**Command line:**
```bash
python scripts/generate.py "a brave knight with golden armor"
```

**Web interface:**
```bash
python app/app.py
```
Then open http://localhost:7860 in your browser.

## Project Structure

```
PixelForge/
├── data/
│   ├── raw/          # Original images
│   ├── processed/    # Processed training images
│   └── captions/     # Text captions
├── models/           # Trained model weights
├── outputs/          # Generated images
├── scripts/
│   ├── prepare_dataset.py   # Data preprocessing
│   ├── download_sample_data.py  # Dataset download
│   ├── train_lora.py        # LoRA training
│   └── generate.py          # Image generation
├── app/
│   └── app.py        # Gradio web interface
└── requirements.txt
```

## Requirements

- Python 3.10+
- NVIDIA GPU with 6GB+ VRAM
- CUDA 12.x

## Training Tips

1. **More data = better results**: Add more pixel art sprites to `data/raw/`
2. **Longer training**: 100+ epochs recommended for good results
3. **Caption quality**: Better captions = better understanding of what to generate
4. **LoRA rank**: Higher rank (8-16) captures more detail but uses more memory

## Example Prompts

- "A warrior knight with silver armor and a magical sword"
- "A cute green slime monster, bouncy, game enemy"
- "A treasure chest with gold coins, shiny, game item"
- "A mystical wizard with purple robes and glowing staff"
- "A fierce dragon boss with red scales and fire breath"

## Tech Stack

- **PyTorch** - Deep learning framework
- **Diffusers** - Stable Diffusion implementation
- **PEFT** - Parameter-efficient fine-tuning (LoRA)
- **Gradio** - Web interface
- **Transformers** - CLIP text encoder

## License

MIT License - Feel free to use for personal or commercial projects!

---

**Built with PixelForge AI**
