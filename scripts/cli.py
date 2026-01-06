"""
PixelForge - Command Line Interface
Main CLI entry point for all PixelForge tools
"""

import os
os.environ['HF_HOME'] = 'D:\\huggingface_cache'
os.environ['TRANSFORMERS_CACHE'] = 'D:\\huggingface_cache'

import argparse
import sys
from pathlib import Path


def cmd_generate(args):
    """Generate a sprite"""
    from generate import generate_sprite
    generate_sprite(
        prompt=args.prompt,
        output_path=args.output,
        steps=args.steps,
        guidance=args.guidance,
        seed=args.seed,
        use_lora=not args.no_lora
    )


def cmd_batch(args):
    """Batch generate sprites"""
    from batch_generate import batch_generate, load_prompts_from_file

    if args.prompts_file:
        prompts = load_prompts_from_file(args.prompts_file)
    else:
        prompts = args.prompts

    batch_generate(
        prompts=prompts,
        output_dir=args.output,
        steps=args.steps,
        guidance=args.guidance,
        use_lora=not args.no_lora
    )


def cmd_upscale(args):
    """Upscale a sprite"""
    from upscale_sprite import upscale_nearest, upscale_with_outline, upscale_hq
    from PIL import Image

    img = Image.open(args.input)

    if args.method == "nearest":
        result = upscale_nearest(img, args.scale)
    elif args.method == "outline":
        result = upscale_with_outline(img, args.scale)
    else:
        result = upscale_hq(img, args.scale if args.scale in [2, 4] else 2)

    output = args.output or f"{Path(args.input).stem}_{args.scale}x.png"
    result.save(output)
    print(f"Saved to: {output}")


def cmd_spritesheet(args):
    """Create or split sprite sheets"""
    from create_sprite_sheet import create_sprite_sheet, split_sprite_sheet

    if args.action == "create":
        create_sprite_sheet(
            image_paths=args.images,
            output_path=args.output,
            columns=args.columns,
            padding=args.padding
        )
    else:
        split_sprite_sheet(
            sheet_path=args.sheet,
            output_dir=args.output,
            columns=args.columns,
            rows=args.rows,
            sprite_size=tuple(args.size)
        )


def cmd_palette(args):
    """Extract color palette"""
    from extract_palette import extract_palette, palette_to_hex, create_palette_image

    palette = extract_palette(args.input, args.colors)
    hex_colors = palette_to_hex(palette)

    print(f"Palette ({len(palette)} colors):")
    for i, (hex_c, rgb) in enumerate(zip(hex_colors, palette)):
        print(f"  {i+1}. {hex_c} - RGB{rgb}")

    if args.visual:
        palette_img = create_palette_image(palette)
        output = args.output or f"{Path(args.input).stem}_palette.png"
        palette_img.save(output)
        print(f"Saved palette image: {output}")


def cmd_analyze(args):
    """Analyze dataset"""
    from dataset_analyzer import analyze_dataset, print_report
    results = analyze_dataset(args.data_dir, args.output)
    print_report(results)


def cmd_train(args):
    """Start training"""
    from train_lora import main as train_main
    train_main(args)


def cmd_info(args):
    """Show system info"""
    import torch

    print("\n=== PIXELFORGE SYSTEM INFO ===\n")
    print(f"Python: {sys.version}")
    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA Available: {torch.cuda.is_available()}")

    if torch.cuda.is_available():
        print(f"CUDA Version: {torch.version.cuda}")
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        props = torch.cuda.get_device_properties(0)
        print(f"VRAM: {props.total_memory / 1e9:.2f} GB")

    print(f"\nHF Cache: {os.environ.get('HF_HOME', 'Not set')}")

    # Check for installed packages
    packages = ["diffusers", "transformers", "peft", "gradio", "PIL"]
    print("\n=== PACKAGES ===")
    for pkg in packages:
        try:
            mod = __import__(pkg)
            version = getattr(mod, "__version__", "installed")
            print(f"  {pkg}: {version}")
        except ImportError:
            print(f"  {pkg}: NOT INSTALLED")


def main():
    parser = argparse.ArgumentParser(
        description="PixelForge - AI Pixel Art Generator",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  pixelforge generate "a brave knight" -o knight.png
  pixelforge batch -f prompts.txt -o ./output
  pixelforge upscale sprite.png -s 4 -m nearest
  pixelforge spritesheet create *.png -o sheet.png
  pixelforge palette sprite.png -c 16 -v
  pixelforge analyze ./data
  pixelforge info
        """
    )

    subparsers = parser.add_subparsers(dest="command", help="Commands")

    # Generate command
    gen_parser = subparsers.add_parser("generate", help="Generate a sprite")
    gen_parser.add_argument("prompt", help="Text prompt")
    gen_parser.add_argument("-o", "--output", help="Output path")
    gen_parser.add_argument("-s", "--steps", type=int, default=30)
    gen_parser.add_argument("-g", "--guidance", type=float, default=7.5)
    gen_parser.add_argument("--seed", type=int, default=-1)
    gen_parser.add_argument("--no-lora", action="store_true")

    # Batch command
    batch_parser = subparsers.add_parser("batch", help="Batch generate sprites")
    batch_parser.add_argument("prompts", nargs="*", help="Prompts")
    batch_parser.add_argument("-f", "--prompts-file", help="File with prompts")
    batch_parser.add_argument("-o", "--output", help="Output directory")
    batch_parser.add_argument("-s", "--steps", type=int, default=30)
    batch_parser.add_argument("-g", "--guidance", type=float, default=7.5)
    batch_parser.add_argument("--no-lora", action="store_true")

    # Upscale command
    up_parser = subparsers.add_parser("upscale", help="Upscale sprites")
    up_parser.add_argument("input", help="Input image")
    up_parser.add_argument("-o", "--output", help="Output path")
    up_parser.add_argument("-s", "--scale", type=int, default=4)
    up_parser.add_argument("-m", "--method", choices=["nearest", "outline", "hq"], default="nearest")

    # Spritesheet command
    sheet_parser = subparsers.add_parser("spritesheet", help="Sprite sheet tools")
    sheet_sub = sheet_parser.add_subparsers(dest="action")

    create_p = sheet_sub.add_parser("create", help="Create sprite sheet")
    create_p.add_argument("images", nargs="+", help="Input images")
    create_p.add_argument("-o", "--output", required=True)
    create_p.add_argument("-c", "--columns", type=int, default=4)
    create_p.add_argument("-p", "--padding", type=int, default=2)

    split_p = sheet_sub.add_parser("split", help="Split sprite sheet")
    split_p.add_argument("sheet", help="Input sprite sheet")
    split_p.add_argument("-o", "--output", required=True)
    split_p.add_argument("-c", "--columns", type=int, required=True)
    split_p.add_argument("-r", "--rows", type=int, required=True)
    split_p.add_argument("-s", "--size", type=int, nargs=2, required=True)

    # Palette command
    pal_parser = subparsers.add_parser("palette", help="Extract color palette")
    pal_parser.add_argument("input", help="Input image")
    pal_parser.add_argument("-c", "--colors", type=int, default=16)
    pal_parser.add_argument("-o", "--output", help="Output path")
    pal_parser.add_argument("-v", "--visual", action="store_true")

    # Analyze command
    ana_parser = subparsers.add_parser("analyze", help="Analyze dataset")
    ana_parser.add_argument("data_dir", help="Data directory")
    ana_parser.add_argument("-o", "--output", help="Save JSON report")

    # Info command
    subparsers.add_parser("info", help="Show system info")

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        return

    commands = {
        "generate": cmd_generate,
        "batch": cmd_batch,
        "upscale": cmd_upscale,
        "spritesheet": cmd_spritesheet,
        "palette": cmd_palette,
        "analyze": cmd_analyze,
        "info": cmd_info,
    }

    if args.command in commands:
        commands[args.command](args)


if __name__ == "__main__":
    main()
