# Step 1.3 Fourier Filtering & Complex Field Reconstruction
# Filter the sideband and do Fourier Transformation

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.holography import (
    load_hologram,
    reconstruct_field_from_sideband,
)

ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results" / "phase1"
OUTPUTS_DIR = ROOT / "outputs" / "phase1"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

# Use SB1 (lower-left sideband)
# If your detected peaks are slightly different, replace these using your actual outputs.
specimen_peak = (208, 209)
background_peak = (208, 209)

# shared sideband center: use same convention for specimen and background
shared_peak = (
    int(round((specimen_peak[0] + background_peak[0]) / 2)),
    int(round((specimen_peak[1] + background_peak[1]) / 2)),
)

radius = 110


def save_field_images(field, prefix):
    amplitude = np.abs(field)
    phase = np.angle(field)

    # amplitude display
    fig, ax = plt.subplots(figsize=(5, 5))
    im = ax.imshow(amplitude, cmap="gray")
    ax.set_title(f"{prefix} Amplitude")
    ax.set_xlabel("x (pixels)")
    ax.set_ylabel("y (pixels)")
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / f"{prefix.lower()}_raw_amplitude.png", dpi=200)
    plt.close(fig)

    # phase display
    fig, ax = plt.subplots(figsize=(5, 5))
    im = ax.imshow(phase, cmap="gray")
    ax.set_title(f"{prefix} Phase")
    ax.set_xlabel("x (pixels)")
    ax.set_ylabel("y (pixels)")
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / f"{prefix.lower()}_raw_phase.png", dpi=200)
    plt.close(fig)


def save_filter_visualization(log_spectrum, mask, prefix):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    axes[0].imshow(log_spectrum, cmap="gray", origin="lower")
    axes[0].set_title(f"{prefix} log spectrum")

    axes[1].imshow(mask, cmap="gray", origin="lower")
    axes[1].set_title(f"{prefix} circular mask")

    axes[2].imshow(log_spectrum * mask, cmap="gray", origin="lower")
    axes[2].set_title(f"{prefix} masked spectrum")

    for ax in axes:
        ax.set_xlabel("Frequency bin x")
        ax.set_ylabel("Frequency bin y")

    fig.tight_layout()
    fig.savefig(RESULTS_DIR / f"{prefix.lower()}_filtering.png", dpi=200)
    plt.close(fig)


def main():
    specimen = load_hologram(DATA_DIR / "000000" / "001.png")
    background = load_hologram(DATA_DIR / "bg" / "001.png")

    specimen_field, specimen_spectrum, specimen_mask, _, _ = reconstruct_field_from_sideband(
        specimen, shared_peak, radius
    )
    background_field, background_spectrum, background_mask, _, _ = reconstruct_field_from_sideband(
        background, shared_peak, radius
    )

    np.save(OUTPUTS_DIR / "specimen_field_raw.npy", specimen_field)
    np.save(OUTPUTS_DIR / "background_field_raw.npy", background_field)

    save_field_images(specimen_field, "Specimen")
    save_field_images(background_field, "Background")

    save_filter_visualization(
        np.log1p(np.abs(specimen_spectrum)), specimen_mask, "Specimen"
    )
    save_filter_visualization(
        np.log1p(np.abs(background_spectrum)), background_mask, "Background"
    )

    print(f"Using shared sideband center: {shared_peak}")
    print(f"Using circular filter radius: {radius}")
    print("Saved raw complex fields to outputs/phase1/")
    print("Saved figures to results/phase1/")
    print("Step 1.3: PASS")


if __name__ == "__main__":
    main()
