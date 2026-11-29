# Step 3.1 Brightfield Imaging
# Create bright field imaging from the optimal focal plane. 
# Save images for both full-range and enhanced. 

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.config import CONFIG
from src.propagation import angular_spectrum_propagate


ROOT = Path(__file__).resolve().parents[2]

INPUT_DIR = ROOT / "outputs" / "phase1"
OUTPUT_DIR = ROOT / "outputs" / "phase3"
RESULTS_DIR = ROOT / "results" / "phase3"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def normalize_fields(specimen, background):
    if specimen.shape != background.shape:
        raise ValueError("Specimen/background shapes do not match")

    threshold = 1e-3 * np.median(np.abs(background))

    safe_background = np.where(
        np.abs(background) < threshold,
        threshold * np.exp(1j * np.angle(background)),
        background,
    )

    return specimen / safe_background


def main():
    # Best focal plane selected in Phase 2
    z_um = -10.0
    z = z_um * 1e-6

    specimen = np.load(
        INPUT_DIR / "specimen_field_raw.npy"
    )
    background = np.load(
        INPUT_DIR / "background_field_raw.npy"
    )

    parameters = {
        "pixel_pitch": CONFIG.object_pixel_pitch,
        "wavelength": CONFIG.wavelength,
        "refractive_index": CONFIG.refractive_index,
    }

    # Propagate both fields to the same focal plane
    specimen_z = angular_spectrum_propagate(
        specimen, z=z, **parameters
    )
    background_z = angular_spectrum_propagate(
        background, z=z, **parameters
    )

    # Background normalization at z*
    field = normalize_fields(specimen_z, background_z)

    # Brightfield intensity
    intensity = np.abs(field) ** 2

    assert np.all(np.isfinite(field))
    assert np.all(np.isfinite(intensity))

    # Save numerical results
    np.save(
        OUTPUT_DIR / "focused_field.npy",
        field,
    )
    np.save(
        OUTPUT_DIR / "brightfield_intensity.npy",
        intensity,
    )

    # Compare full-range and contrast-enhanced displays
    full_limits = (
        intensity.min(),
        intensity.max(),
    )
    enhanced_limits = np.percentile(
        intensity, [1, 99]
    )

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    images = [
        (
            intensity,
            "Brightfield - Full Range",
            full_limits,
        ),
        (
            intensity,
            "Brightfield - Enhanced",
            enhanced_limits,
        ),
    ]

    for ax, (image, title, limits) in zip(axes, images):
        im = ax.imshow(
            image,
            cmap="gray",
            vmin=limits[0],
            vmax=limits[1],
        )
        ax.set_title(title)
        ax.set_xlabel("x (pixels)")
        ax.set_ylabel("y (pixels)")
        fig.colorbar(im, ax=ax, shrink=0.8)

    fig.suptitle(f"Brightfield at z = {z_um:+.1f} um")
    fig.tight_layout()

    output = RESULTS_DIR / "brightfield.png"
    fig.savefig(output, dpi=200)
    plt.close(fig)

    print("Brightfield Imaging")
    print("-" * 50)
    print(f"Focal plane: {z_um:+.2f} um")
    print(f"Field shape: {field.shape}")
    print(f"Intensity min: {intensity.min():.6f}")
    print(f"Intensity max: {intensity.max():.6f}")
    print(f"Intensity median: {np.median(intensity):.6f}")
    print(f"Intensity P1-P99: {enhanced_limits}")
    print(f"Saved: {output}")
    print("\nStep 3.1: PASS")


if __name__ == "__main__":
    main()
