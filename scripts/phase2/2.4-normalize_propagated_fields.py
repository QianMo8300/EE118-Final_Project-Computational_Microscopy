# Step 2.4 Depth-wise Background Normalization
# Normalize the two lights after propagation

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
INPUT_DIR = ROOT / "outputs" / "phase2"
RESULTS_DIR = ROOT / "results" / "phase2"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def normalize_fields(specimen, background):
    if specimen.shape != background.shape:
        raise ValueError("Specimen/background shapes do not match")

    threshold = 1e-3 * np.median(np.abs(background))

    protected = np.count_nonzero(
        np.abs(background) < threshold
    )

    safe_background = np.where(
        np.abs(background) < threshold,
        threshold * np.exp(1j * np.angle(background)),
        background,
    )

    return specimen / safe_background, protected


def main():
    specimen = np.load(
        INPUT_DIR / "specimen_z_plus5um.npy"
    )

    background = np.load(
        INPUT_DIR / "background_z_plus5um.npy"
    )

    normalized, protected = normalize_fields(
        specimen, background
    )

    amplitude = np.abs(normalized)
    phase = np.angle(normalized)

    assert np.all(np.isfinite(normalized))

    # Save the complete complex field
    output_field = INPUT_DIR / "normalized_z_plus5um.npy"
    np.save(output_field, normalized)

    # Plot amplitude and phase
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    amp_limits = np.percentile(amplitude, [1, 99])
    phase_limits = np.percentile(phase, [1, 99])

    im0 = axes[0].imshow(
        amplitude,
        cmap="gray",
        vmin=amp_limits[0],
        vmax=amp_limits[1],
    )

    axes[0].set_title("Amplitude at z = +5 um")
    fig.colorbar(im0, ax=axes[0], shrink=0.8)

    im1 = axes[1].imshow(
        phase,
        cmap="twilight",
        vmin=phase_limits[0],
        vmax=phase_limits[1],
    )

    axes[1].set_title("Wrapped Phase at z = +5 um")
    fig.colorbar(im1, ax=axes[1], shrink=0.8)

    for ax in axes:
        ax.set_xlabel("x (pixels)")
        ax.set_ylabel("y (pixels)")

    fig.tight_layout()

    output_image = RESULTS_DIR / "normalized_z_plus5um.png"
    fig.savefig(output_image, dpi=200)
    plt.close(fig)

    print("Depth-wise Background Normalization")
    print("-" * 50)
    print(f"Field shape: {normalized.shape}")
    print(f"Protected background pixels: {protected}/{background.size}")
    print(f"Amplitude median: {np.median(amplitude):.6f}")
    print(f"Amplitude P1-P99: {amp_limits}")
    print(f"Phase P1-P99 (rad): {phase_limits}")
    print(f"Complex field saved: {output_field}")
    print(f"Visualization saved: {output_image}")
    print("\nStep 2.4: PASS")


if __name__ == "__main__":
    main()
