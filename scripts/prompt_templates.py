"""
PixelForge - Prompt Templates
Pre-defined prompt templates for consistent sprite generation
"""

from dataclasses import dataclass
from typing import Dict, List, Optional
import random


@dataclass
class PromptTemplate:
    """Template for generating prompts"""
    name: str
    template: str
    style_suffix: str
    negative_prompt: str
    tags: List[str]


# Core style templates
STYLE_TEMPLATES = {
    "16bit": PromptTemplate(
        name="16-bit Retro",
        template="{subject}, pixel art, 16-bit style, retro gaming, game sprite",
        style_suffix="pixelated, vibrant colors, clean pixels",
        negative_prompt="blurry, low quality, photorealistic, 3d render, photograph, anti-aliased",
        tags=["retro", "snes", "genesis", "classic"]
    ),
    "8bit": PromptTemplate(
        name="8-bit Classic",
        template="{subject}, pixel art, 8-bit style, NES style, classic gaming sprite",
        style_suffix="limited colors, chunky pixels, nostalgic",
        negative_prompt="blurry, high resolution, photorealistic, 3d render, too many colors",
        tags=["nes", "retro", "classic", "minimal"]
    ),
    "modern": PromptTemplate(
        name="Modern Pixel",
        template="{subject}, modern pixel art, detailed sprite, indie game style",
        style_suffix="high detail pixels, vibrant, professional sprite",
        negative_prompt="blurry, photorealistic, 3d render, photograph",
        tags=["indie", "modern", "detailed", "hd"]
    ),
    "isometric": PromptTemplate(
        name="Isometric",
        template="{subject}, isometric pixel art, isometric view, game asset",
        style_suffix="isometric perspective, clean edges, tileable",
        negative_prompt="flat, blurry, photorealistic, 3d render, wrong perspective",
        tags=["isometric", "strategy", "building", "3d-like"]
    ),
    "chibi": PromptTemplate(
        name="Chibi Style",
        template="{subject}, chibi pixel art, cute sprite, kawaii style",
        style_suffix="big head, small body, adorable, expressive",
        negative_prompt="realistic proportions, scary, blurry, photorealistic",
        tags=["cute", "chibi", "kawaii", "cartoon"]
    ),
    "dark": PromptTemplate(
        name="Dark Fantasy",
        template="{subject}, dark pixel art, gothic style, fantasy sprite",
        style_suffix="moody lighting, dark colors, atmospheric",
        negative_prompt="bright, cheerful, blurry, photorealistic",
        tags=["dark", "gothic", "fantasy", "moody"]
    )
}


# Character templates
CHARACTER_TEMPLATES = {
    "hero": "{class} hero, {gender}, {armor} armor, {weapon}, heroic pose",
    "monster": "{type} monster, {size} size, {element} element, menacing",
    "npc": "{role} NPC, {personality}, {outfit}, friendly design",
    "boss": "{type} boss monster, large and imposing, {element} powers, epic design",
    "pet": "cute {animal} companion, {color} colored, adorable, loyal"
}


# Item templates
ITEM_TEMPLATES = {
    "weapon": "{material} {weapon_type}, {enchantment}, detailed handle, game item",
    "armor": "{material} {armor_piece}, {style} style, protective gear",
    "potion": "{color} potion bottle, {effect} potion, glowing, magical",
    "treasure": "{material} treasure chest, {condition}, {contents}",
    "food": "{food_item}, delicious looking, game item, pickup"
}


# Environment templates
ENVIRONMENT_TEMPLATES = {
    "tile": "{biome} ground tile, seamless, tileable, top-down view",
    "prop": "{environment} {prop}, decorative, game asset",
    "building": "{style} {building_type}, game building, detailed facade"
}


def fill_template(template: str, **kwargs) -> str:
    """Fill in template placeholders with provided values"""
    result = template
    for key, value in kwargs.items():
        placeholder = "{" + key + "}"
        result = result.replace(placeholder, str(value))
    return result


def generate_character_prompt(
    character_type: str = "hero",
    style: str = "16bit",
    **attributes
) -> Dict[str, str]:
    """Generate a complete character prompt"""
    if character_type not in CHARACTER_TEMPLATES:
        character_type = "hero"

    if style not in STYLE_TEMPLATES:
        style = "16bit"

    # Fill character template
    char_template = CHARACTER_TEMPLATES[character_type]
    subject = fill_template(char_template, **attributes)

    # Apply style template
    style_template = STYLE_TEMPLATES[style]
    full_prompt = style_template.template.format(subject=subject)
    full_prompt += ", " + style_template.style_suffix

    return {
        "prompt": full_prompt,
        "negative_prompt": style_template.negative_prompt,
        "style": style_template.name,
        "subject": subject
    }


def generate_item_prompt(
    item_type: str = "weapon",
    style: str = "16bit",
    **attributes
) -> Dict[str, str]:
    """Generate an item prompt"""
    if item_type not in ITEM_TEMPLATES:
        item_type = "weapon"

    if style not in STYLE_TEMPLATES:
        style = "16bit"

    item_template = ITEM_TEMPLATES[item_type]
    subject = fill_template(item_template, **attributes)

    style_template = STYLE_TEMPLATES[style]
    full_prompt = style_template.template.format(subject=subject)

    return {
        "prompt": full_prompt,
        "negative_prompt": style_template.negative_prompt,
        "style": style_template.name
    }


def get_random_prompt(category: str = "character") -> str:
    """Generate a random prompt for testing"""
    templates = {
        "character": [
            "a brave knight with golden armor",
            "a fire mage casting spell",
            "a rogue thief with daggers",
            "a nature druid with staff",
            "an armored paladin",
        ],
        "monster": [
            "a green slime monster",
            "a skeleton warrior",
            "a fire dragon",
            "a ghost spirit",
            "a goblin warrior",
        ],
        "item": [
            "a legendary sword",
            "a healing potion",
            "a treasure chest",
            "a magic wand",
            "a shield with emblem",
        ]
    }

    prompts = templates.get(category, templates["character"])
    return random.choice(prompts)


def list_templates():
    """List all available templates"""
    print("\n=== STYLE TEMPLATES ===")
    for key, template in STYLE_TEMPLATES.items():
        print(f"  {key}: {template.name}")
        print(f"      Tags: {', '.join(template.tags)}")

    print("\n=== CHARACTER TEMPLATES ===")
    for key, template in CHARACTER_TEMPLATES.items():
        print(f"  {key}: {template}")

    print("\n=== ITEM TEMPLATES ===")
    for key, template in ITEM_TEMPLATES.items():
        print(f"  {key}: {template}")


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Prompt template generator")
    parser.add_argument("--list", "-l", action="store_true", help="List all templates")
    parser.add_argument("--style", "-s", default="16bit", help="Style template")
    parser.add_argument("--type", "-t", default="character", help="Prompt type")
    parser.add_argument("--random", "-r", action="store_true", help="Generate random prompt")

    args = parser.parse_args()

    if args.list:
        list_templates()
    elif args.random:
        prompt = get_random_prompt(args.type)
        style = STYLE_TEMPLATES.get(args.style, STYLE_TEMPLATES["16bit"])
        full = style.template.format(subject=prompt)
        print(f"Prompt: {full}")
        print(f"Negative: {style.negative_prompt}")
    else:
        list_templates()


if __name__ == "__main__":
    main()
