# Step 0.4 Load and Inspect Holograms

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "results" / "phase0"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_image(path):
    with Image.open(path) as img:
        image = np.asarray(img.convert("L"))

    return image


def main():
    specimen = load_image(DATA_DIR / "000000" / "001.png")
    background = load_image(DATA_DIR / "bg" / "001.png")

    assert specimen.shape == background.shape == (976, 976)

    print("Normal Illumination: 001.png")
    print("-" * 55)

    for name, image in [
        ("Specimen", specimen),
        ("Background", background),
    ]:
        print(
            f"{name:12s} | "
            f"shape={image.shape} | "
            f"dtype={image.dtype} | "
            f"min={image.min():3d} | " // minimum pixel value
            f"max={image.max():3d} | " // maximum pixel value
            f"mean={image.mean():.2f} | "
            f"std={image.std():.2f}"
        )

    # Compare raw holograms
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for ax, image, title in zip(
        axes,
        [specimen, background],
        ["Specimen Hologram", "Background Hologram"],
    ):
        ax.imshow(image, cmap="gray", vmin=0, vmax=255)
        ax.set_title(title)
        ax.set_xlabel("x (pixels)")
        ax.set_ylabel("y (pixels)")

    fig.suptitle("Normal Illumination - 001.png")
    fig.tight_layout()

    output_path = OUTPUT_DIR / "raw_holograms.png"
    fig.savefig(output_path, dpi=200)
    plt.close(fig)

    # Intensity distributions
    fig, ax = plt.subplots(figsize=(8, 5))

    bins = np.arange(257)

    ax.hist(
        specimen.ravel(),
        bins=bins,
        alpha=0.5,
        label="Specimen",
        density=True,
    )
    ax.hist(
        background.ravel(),
        bins=bins,
        alpha=0.5,
        label="Background",
        density=True,
    )

    ax.set_xlabel("Pixel intensity")
    ax.set_ylabel("Probability density")
    ax.set_title("Hologram Intensity Distributions")
    ax.legend()
    ax.grid(alpha=0.2)

    fig.tight_layout()

    histogram_path = OUTPUT_DIR / "intensity_histograms.png"
    fig.savefig(histogram_path, dpi=200)
    plt.close(fig)

    print("\nSaved figures:")
    print(output_path)
    print(histogram_path)
    print("\nStep 0.4: PASS")


if __name__ == "__main__":
    main()
