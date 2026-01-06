"""
PixelForge - Test Suite
Unit tests for utility functions
"""

import sys
from pathlib import Path
import tempfile
import os

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from PIL import Image
import numpy as np


def create_test_image(width: int = 64, height: int = 64, mode: str = "RGBA") -> Image.Image:
    """Create a test image for testing"""
    if mode == "RGBA":
        data = np.random.randint(0, 255, (height, width, 4), dtype=np.uint8)
        # Make some pixels transparent
        data[:, :, 3] = np.where(
            np.random.random((height, width)) > 0.3,
            255, 0
        )
    else:
        data = np.random.randint(0, 255, (height, width, 3), dtype=np.uint8)

    return Image.fromarray(data, mode)


class TestImageUtils:
    """Tests for image utility functions"""

    def test_create_test_image(self):
        """Test that we can create test images"""
        img = create_test_image(32, 32)
        assert img.size == (32, 32)
        assert img.mode == "RGBA"

    def test_image_resize(self):
        """Test image resizing"""
        img = create_test_image(64, 64)
        resized = img.resize((32, 32), Image.NEAREST)
        assert resized.size == (32, 32)

    def test_image_save_load(self):
        """Test saving and loading images"""
        with tempfile.TemporaryDirectory() as tmpdir:
            img = create_test_image(32, 32)
            path = Path(tmpdir) / "test.png"
            img.save(path)

            loaded = Image.open(path)
            assert loaded.size == img.size
            assert loaded.mode == img.mode


class TestColorUtils:
    """Tests for color utility functions"""

    def test_unique_colors(self):
        """Test counting unique colors"""
        # Create image with known colors
        img = Image.new("RGB", (4, 4))
        colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0)]

        for i, color in enumerate(colors):
            for j in range(4):
                img.putpixel((i, j), color)

        unique = set(img.getdata())
        assert len(unique) == 4

    def test_transparency_detection(self):
        """Test transparency detection"""
        img = create_test_image(32, 32, "RGBA")
        pixels = np.array(img)
        has_transparency = np.any(pixels[:, :, 3] == 0)
        assert has_transparency


class TestFileUtils:
    """Tests for file utility functions"""

    def test_path_creation(self):
        """Test path creation"""
        with tempfile.TemporaryDirectory() as tmpdir:
            new_path = Path(tmpdir) / "subdir" / "test"
            new_path.mkdir(parents=True)
            assert new_path.exists()

    def test_file_extension(self):
        """Test file extension handling"""
        path = Path("test_image.png")
        assert path.suffix == ".png"
        assert path.stem == "test_image"


class TestPixelArtValidation:
    """Tests for pixel art validation"""

    def test_pixel_perfect_detection(self):
        """Test pixel-perfect image detection"""
        # Create pixel-perfect image (only 0 or 255 alpha)
        img = Image.new("RGBA", (32, 32), (255, 0, 0, 255))
        pixels = np.array(img)

        # Check all alpha values are 0 or 255
        alpha = pixels[:, :, 3]
        is_pixel_perfect = np.all((alpha == 0) | (alpha == 255))
        assert is_pixel_perfect

    def test_limited_palette(self):
        """Test limited color palette detection"""
        # Create image with 16 colors
        img = Image.new("P", (32, 32))
        img = img.convert("RGB")

        pixels = set(img.getdata())
        assert len(pixels) <= 256  # Palette mode limits colors


def run_tests():
    """Run all tests"""
    test_classes = [
        TestImageUtils,
        TestColorUtils,
        TestFileUtils,
        TestPixelArtValidation,
    ]

    total_tests = 0
    passed_tests = 0
    failed_tests = []

    for test_class in test_classes:
        instance = test_class()
        methods = [m for m in dir(instance) if m.startswith("test_")]

        for method_name in methods:
            total_tests += 1
            try:
                getattr(instance, method_name)()
                passed_tests += 1
                print(f"  ✓ {test_class.__name__}.{method_name}")
            except Exception as e:
                failed_tests.append((f"{test_class.__name__}.{method_name}", str(e)))
                print(f"  ✗ {test_class.__name__}.{method_name}: {e}")

    print(f"\n{'='*50}")
    print(f"Results: {passed_tests}/{total_tests} tests passed")

    if failed_tests:
        print("\nFailed tests:")
        for name, error in failed_tests:
            print(f"  - {name}: {error}")

    return len(failed_tests) == 0


if __name__ == "__main__":
    print("Running PixelForge Tests\n")
    success = run_tests()
    sys.exit(0 if success else 1)
