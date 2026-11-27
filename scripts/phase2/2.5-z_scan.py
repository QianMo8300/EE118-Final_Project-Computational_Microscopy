# Step 2.5 Z-scan / Numerical Refocusing


from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.config import CONFIG
from src.propagation import angular_spectrum_propagate


ROOT = Path(__file__).resolve().parents[2]
INPUT_DIR = ROOT / "outputs" / "phase1"
RESULTS_DIR = ROOT / "results" / "phase2"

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


def plot_z_scan(images, z_values, limits, cmap, title, filename):
    fig, axes = plt.subplots(7, 3, figsize=(12, 25))

    for ax, z_um, image in zip(axes.flat, z_values, images):
        ax.imshow(
            image,
            cmap=cmap,
            vmin=limits[0],
            vmax=limits[1],
        )
        ax.set_title(f"z = {z_um:+.0f} um")
        ax.axis("off")

    fig.suptitle(title, fontsize=16)
    fig.tight_layout(rect=[0, 0, 1, 0.98])

    output = RESULTS_DIR / filename
    fig.savefig(output, dpi=160)
    plt.close(fig)

    print(f"Saved: {output}")


def main():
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

    z_values = np.arange(-10, 11, 1)

    # Fixed display limits from z = 0
    reference = normalize_fields(specimen, background)

    amp_limits = np.percentile(
        np.abs(reference), [1, 99]
    )
    phase_limits = np.percentile(
        np.angle(reference), [1, 99]
    )

    amplitudes = []
    phases = []

    for z_um in z_values:
        z = z_um * 1e-6

        # Propagate specimen and background separately
        specimen_z = angular_spectrum_propagate(
            specimen, z=z, **parameters
        )
        background_z = angular_spectrum_propagate(
            background, z=z, **parameters
        )

        # Normalize only after propagation
        normalized_z = normalize_fields(
            specimen_z, background_z
        )

        if not np.all(np.isfinite(normalized_z)):
            raise ValueError(
                f"Non-finite field at z = {z_um} um"
            )

        amplitudes.append(np.abs(normalized_z))
        phases.append(np.angle(normalized_z))

        print(f"Processed z = {z_um:+.0f} um")

    plot_z_scan(
        amplitudes,
        z_values,
        amp_limits,
        "gray",
        "Amplitude Z-scan",
        "z_scan_amplitude.png",
    )

    plot_z_scan(
        phases,
        z_values,
        phase_limits,
        "twilight",
        "Phase Z-scan",
        "z_scan_phase.png",
    )

    print("\nZ-scan complete")
    print(f"Depth range: {z_values[0]} to {z_values[-1]} um")
    print(f"Number of planes: {len(z_values)}")
    print(f"Fixed amplitude limits: {amp_limits}")
    print(f"Fixed phase limits: {phase_limits}")
    print("Step 2.5: PASS")


if __name__ == "__main__":
    main()
