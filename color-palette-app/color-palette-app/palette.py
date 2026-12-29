"""Find the dominant colours of an image with K-means clustering."""
import numpy as np
from PIL import Image, ImageOps
from sklearn.cluster import KMeans

WORK_SIZE = 150  # the image is shrunk to fit in 150x150 pixels first: fast, and the colours stay the same


def prepare(image):
    """Return a small RGB copy of any PIL image (handles phone rotation, transparency and greyscale)."""
    image = ImageOps.exif_transpose(image)
    if image.mode in ("RGBA", "LA", "P"):
        rgba = image.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))  # transparent areas become white
        image = Image.alpha_composite(background, rgba)
    image = image.convert("RGB")
    image.thumbnail((WORK_SIZE, WORK_SIZE))
    return image


def extract(image, k=5, seed=42):
    """Return a list of (rgb, share) for the k main colours, biggest share first.
    rgb is a tuple of three ints (0-255) and share is the fraction of pixels (the shares add up to 1)."""
    pixels = np.asarray(prepare(image), dtype=np.float64).reshape(-1, 3)
    k = max(1, min(k, len(np.unique(pixels, axis=0))))  # an image cannot have more groups than different colours
    model = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(pixels)
    shares = np.bincount(model.labels_, minlength=k) / len(pixels)
    centres = np.clip(np.rint(model.cluster_centers_), 0, 255).astype(int)
    order = np.argsort(shares)[::-1]
    return [(tuple(int(c) for c in centres[i]), float(shares[i])) for i in order]


def recolour(image, colours):
    """Repaint the image using only the palette colours (each pixel gets its nearest palette colour)."""
    small = prepare(image)
    pixels = np.asarray(small, dtype=np.float64).reshape(-1, 3)
    palette = np.array([c for c, _ in colours], dtype=np.float64)
    nearest = np.argmin(((pixels[:, None, :] - palette[None, :, :]) ** 2).sum(axis=2), axis=1)
    return Image.fromarray(palette[nearest].reshape(small.size[1], small.size[0], 3).astype(np.uint8))


def to_hex(rgb):
    return "#{:02X}{:02X}{:02X}".format(*rgb)


def text_colour(rgb):
    """Black or white, whichever is easier to read on top of this colour."""
    r, g, b = rgb
    return "#000000" if 0.299 * r + 0.587 * g + 0.114 * b > 150 else "#FFFFFF"


def sample_image(width=480, height=320):
    """A made-up sunset picture, so the app works before anyone uploads anything."""
    y = np.linspace(0, 1, height)[:, None, None]
    top, middle, bottom = np.array([30, 40, 110]), np.array([240, 120, 70]), np.array([20, 25, 45])
    sky = np.where(y < 0.6, top + (middle - top) * (y / 0.6), middle)
    xx, yy = np.meshgrid(np.arange(width), np.arange(height))
    sun = ((xx - width * 0.5) ** 2 + (yy - height * 0.55) ** 2) < (height * 0.16) ** 2
    img = np.broadcast_to(sky, (height, width, 3)).copy()
    img[sun] = [255, 225, 120]
    img[yy > height * 0.62] = bottom  # dark sea
    return Image.fromarray(img.astype(np.uint8))
