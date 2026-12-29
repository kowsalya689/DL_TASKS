import io
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from palette import extract, prepare, recolour, sample_image, text_colour, to_hex  # noqa: E402


def stripes(colours_and_shares, height=100, width=100):
    """An image made of horizontal stripes of exact colours, with the given shares of the height."""
    img = np.zeros((height, width, 3), dtype=np.uint8)
    row = 0
    for colour, share in colours_and_shares:
        rows = round(share * height)
        img[row:row + rows] = colour
        row += rows
    return Image.fromarray(img)


def close(a, b, tolerance=3):
    return all(abs(x - y) <= tolerance for x, y in zip(a, b))


def test_finds_known_colours_and_their_shares():
    red, green, blue = (220, 30, 30), (30, 180, 60), (40, 60, 200)
    palette = extract(stripes([(red, 0.5), (green, 0.3), (blue, 0.2)]), k=3)
    assert [close(c, want) for (c, _), want in zip(palette, [red, green, blue])] == [True, True, True]
    assert [round(s, 2) for _, s in palette] == [0.5, 0.3, 0.2]


def test_shares_add_up_to_one_and_are_sorted():
    palette = extract(sample_image(), k=6)
    shares = [s for _, s in palette]
    assert sum(shares) == pytest.approx(1.0)
    assert shares == sorted(shares, reverse=True)


def test_same_result_every_time():
    assert extract(sample_image(), k=5) == extract(sample_image(), k=5)


def test_more_colours_requested_than_exist():
    palette = extract(stripes([((255, 0, 0), 0.5), ((0, 0, 255), 0.5)]), k=8)
    assert len(palette) == 2


def test_single_colour_and_single_pixel_images():
    assert extract(Image.new("RGB", (40, 40), (10, 200, 30)), k=4) == [((10, 200, 30), 1.0)]
    assert extract(Image.new("RGB", (1, 1), (5, 6, 7)), k=3) == [((5, 6, 7), 1.0)]


def test_greyscale_and_transparent_images_work():
    grey = Image.new("L", (30, 30), 128)
    assert close(extract(grey, k=2)[0][0], (128, 128, 128))
    transparent = Image.new("RGBA", (30, 30), (255, 0, 0, 0))  # fully see-through
    assert close(extract(transparent, k=2)[0][0], (255, 255, 255))  # shown as white


def test_phone_photo_rotation_is_respected():
    exif = Image.Exif()
    exif[274] = 6  # the "rotate 90 degrees" flag that phones add to photos
    buffer = io.BytesIO()
    Image.new("RGB", (60, 20), (200, 0, 0)).save(buffer, format="JPEG", exif=exif)
    buffer.seek(0)
    assert prepare(Image.open(buffer)).size == (20, 60)


def test_large_images_are_shrunk():
    assert max(prepare(Image.new("RGB", (4000, 3000), (1, 2, 3))).size) == 150


def test_recolour_uses_only_palette_colours():
    image = sample_image()
    palette = extract(image, k=4)
    result = np.asarray(recolour(image, palette)).reshape(-1, 3)
    assert {tuple(p) for p in np.unique(result, axis=0)} <= {c for c, _ in palette}


def test_hex_and_readable_text_colour():
    assert to_hex((255, 0, 128)) == "#FF0080"
    assert to_hex((0, 0, 0)) == "#000000"
    assert text_colour((255, 255, 255)) == "#000000"
    assert text_colour((10, 10, 40)) == "#FFFFFF"
