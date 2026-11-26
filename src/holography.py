# Step 1.3 Fourier Filtering & Complex Field Reconstruction
# Essential Functions for Fourier Transformation

from pathlib import Path
import numpy as np
from PIL import Image


def load_hologram(path):
    with Image.open(path) as img:
        if img.mode != "L":
            raise ValueError(f"Expected grayscale image, got {img.mode} at {path}")
        return np.asarray(img, dtype=np.float64)


def compute_shifted_spectrum(hologram):
    return np.fft.fftshift(np.fft.fft2(hologram))


def make_circular_mask(shape, center, radius):
    h, w = shape
    cy, cx = center

    y, x = np.ogrid[:h, :w]
    mask = (x - cx) ** 2 + (y - cy) ** 2 <= radius ** 2
    return mask


def shift_spectrum_to_center(spectrum, peak_xy):
    """
    spectrum: fftshifted spectrum
    peak_xy: (x, y) in shifted-spectrum coordinates
    """
    h, w = spectrum.shape
    cx = w // 2
    cy = h // 2

    px, py = peak_xy
    shift_x = cx - px
    shift_y = cy - py

    centered = np.roll(spectrum, shift=(shift_y, shift_x), axis=(0, 1))
    return centered


def reconstruct_field_from_sideband(hologram, peak_xy, radius):
    spectrum = compute_shifted_spectrum(hologram)

    # note: mask function expects (row_center, col_center) = (y, x)
    mask = make_circular_mask(
        spectrum.shape,
        center=(peak_xy[1], peak_xy[0]),
        radius=radius,
    )

    filtered = spectrum * mask
    centered = shift_spectrum_to_center(filtered, peak_xy)

    field = np.fft.ifft2(np.fft.ifftshift(centered))
    return field, spectrum, mask, filtered, centered
