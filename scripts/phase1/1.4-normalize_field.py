# Step 1.4 Background Normalization

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent.parent.parent
OUTPUTS_DIR = ROOT / "outputs" / "phase1"
RESULTS_DIR = ROOT / "results" / "phase1"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def normalize_field(specimen, background):
    if specimen.shape != background.shape:
        raise ValueError("Specimen and background shapes do not match")

    # Avoid division by extremely small background amplitudes
    threshold = 1e-3 * np.median(np.abs(background))

    safe_background = np.where(
        np.abs(background) < threshold,
        threshold * np.exp(1j * np.angle(background)),
        background,
    )

    return specimen / safe_background


def main():
    specimen = np.load(OUTPUTS_DIR / "specimen_field_raw.npy")
    background = np.load(OUTPUTS_DIR / "background_field_raw.npy")

    normalized = normalize_field(specimen, background)

    amplitude = np.abs(normalized)
    phase = np.angle(normalized)

    np.save(OUTPUTS_DIR / "normalized_field.npy", normalized)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    im0 = axes[0].imshow(
        amplitude,
        cmap="gray",
        vmin=np.percentile(amplitude, 1),
        vmax=np.percentile(amplitude, 99),
    )
    axes[0].set_title("Normalized Amplitude")
    fig.colorbar(im0, ax=axes[0], shrink=0.8)

    im1 = axes[1].imshow(
        phase,
        cmap="gray",
        vmin=-np.pi,
        vmax=np.pi,
    )
    axes[1].set_title("Normalized Phase")
    fig.colorbar(im1, ax=axes[1], shrink=0.8)

    for ax in axes:
        ax.set_xlabel("x (pixels)")
        ax.set_ylabel("y (pixels)")

    fig.tight_layout()

    output_path = RESULTS_DIR / "normalized_field.png"
    fig.savefig(output_path, dpi=200)
    plt.close(fig)

    print(f"Field shape: {normalized.shape}")
    print(f"Amplitude range: {amplitude.min():.4f} to {amplitude.max():.4f}")
    print(f"Phase range: {phase.min():.4f} to {phase.max():.4f} rad")
    print(f"Saved: {output_path}")
    print("Step 1.4: PASS")


if __name__ == "__main__":
    main()
