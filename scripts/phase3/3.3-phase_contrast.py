# Step 3.3 Ideal Phase Plate Simulation
# Multiply the unscattered light by a phase of 90 degree

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.contrast import separate_fields

ROOT = Path(__file__).resolve().parents[2]

INPUT_DIR = ROOT / "outputs" / "phase3"
OUTPUT_DIR = ROOT / "outputs" / "phase3"
RESULTS_DIR = ROOT / "results" / "phase3"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

def main():
    field = np.load(INPUT_DIR / "focused_field.npy")

    # Separate field into unscattered + scattered
    unscattered, scattered = separate_fields(field)

    # Ideal phase plate: shift unscattered field by pi/2
    phase_shift = np.exp(1j * np.pi / 2)
    phase_contrast_field = phase_shift * unscattered + scattered

    # Intensity
    intensity = np.abs(phase_contrast_field) ** 2

    assert np.all(np.isfinite(phase_contrast_field))
    assert np.all(np.isfinite(intensity))

    # Save numerical outputs
    np.save(OUTPUT_DIR / "phase_contrast_field.npy", phase_contrast_field)
    np.save(OUTPUT_DIR / "phase_contrast_intensity.npy", intensity)

    # Visualization ranges
    full_limits = (intensity.min(), intensity.max())
    enhanced_limits = np.percentile(intensity, [1, 99])

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    images = [
        (intensity, "Phase Contrast - Full Range", full_limits),
        (intensity, "Phase Contrast - Enhanced", enhanced_limits),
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

    fig.suptitle("Ideal Phase Contrast at z = -10.0 um")
    fig.tight_layout()

    output = RESULTS_DIR / "phase_contrast.png"
    fig.savefig(output, dpi=200)
    plt.close(fig)

    print("Ideal Phase Contrast")
    print("-" * 50)
    print(f"Field shape: {field.shape}")
    print(f"Phase shift applied to unscattered field: pi/2")
    print(f"Intensity min: {intensity.min():.6f}")
    print(f"Intensity max: {intensity.max():.6f}")
    print(f"Intensity median: {np.median(intensity):.6f}")
    print(f"Intensity P1-P99: {enhanced_limits}")
    print(f"Saved: {output}")
    print("\nStep 3.3: PASS")

if __name__ == "__main__":
    main()
