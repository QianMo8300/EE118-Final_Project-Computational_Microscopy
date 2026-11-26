# Step 1.2 Sideband Detection & Selection

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle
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


def compute_spectrum(image):
    return np.fft.fftshift(np.fft.fft2(image))


def find_peak(spectrum, x_range, y_range):
    x0, x1 = x_range
    y0, y1 = y_range

    region = np.abs(spectrum[y0:y1, x0:x1])

    local_y, local_x = np.unravel_index(
        np.argmax(region), region.shape
    )

    return x0 + local_x, y0 + local_y


def main():
    specimen = load_hologram(
        DATA_DIR / "000000" / "001.png"
    )
    background = load_hologram(
        DATA_DIR / "bg" / "001.png"
    )

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for ax, image, label in zip(
        axes,
        [specimen, background],
        ["Specimen", "Background"],
    ):
        spectrum = compute_spectrum(image)

        peak1 = find_peak(
            spectrum,
            x_range=(120, 300),
            y_range=(120, 300),
        )

        peak2 = find_peak(
            spectrum,
            x_range=(680, 860),
            y_range=(680, 860),
        )

        print(f"{label}:")
        print(f"  Sideband 1 peak: {peak1}")
        print(f"  Sideband 2 peak: {peak2}")

        ax.imshow(
            np.log1p(np.abs(spectrum)),
            cmap="gray",
            origin="lower",
        )

        for peak, color, name in [
            (peak1, "red", "SB1"),
            (peak2, "cyan", "SB2"),
        ]:
            x, y = peak

            ax.plot(x, y, "+", color=color, markersize=12)

            ax.add_patch(
                Circle(
                    (x, y),
                    radius=110,
                    fill=False,
                    edgecolor=color,
                    linewidth=1.5,
                    linestyle="--",
                )
            )

            ax.text(
                x + 15,
                y + 15,
                name,
                color=color,
                fontsize=12,
            )

        ax.set_title(f"{label} Sidebands")
        ax.set_xlabel("Frequency bin x")
        ax.set_ylabel("Frequency bin y")

    fig.tight_layout()

    output = RESULTS_DIR / "sideband_detection.png"
    fig.savefig(output, dpi=200)
    plt.close(fig)

    print(f"\nSaved: {output}")


if __name__ == "__main__":
    main()