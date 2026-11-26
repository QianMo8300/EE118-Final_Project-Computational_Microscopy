# Step 1.1 Visualize Fourier Spectra

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results" / "phase1"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def load_hologram(path):
    with Image.open(path) as img:
        if img.mode != "L":
            raise ValueError(f"Expected grayscale image: {path}")
        return np.asarray(img, dtype=np.float64)


def compute_spectrum(hologram):
    spectrum = np.fft.fft2(hologram)
    spectrum = np.fft.fftshift(spectrum)
    log_magnitude = np.log1p(np.abs(spectrum))
    return log_magnitude


def main():
    specimen = load_hologram(DATA_DIR / "000000" / "001.png")
    background = load_hologram(DATA_DIR / "bg" / "001.png")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for ax, image, title in zip(
        axes,
        [specimen, background],
        ["Specimen Fourier Spectrum", "Background Fourier Spectrum"],
    ):
        spectrum = compute_spectrum(image)

        ax.imshow(spectrum, cmap="gray", origin="lower")
        ax.set_title(title)
        ax.set_xlabel("Frequency bin x")
        ax.set_ylabel("Frequency bin y")

    fig.tight_layout()

    output = RESULTS_DIR / "fourier_spectra.png"
    fig.savefig(output, dpi=200)
    plt.close(fig)

    print(f"Specimen shape: {specimen.shape}")
    print(f"Background shape: {background.shape}")
    print(f"Saved: {output}")
    print("Step 1.1: PASS")


if __name__ == "__main__":
    main()
