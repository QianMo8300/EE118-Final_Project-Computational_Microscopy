from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle

from src.config import CONFIG
from src.holography import (
    load_hologram,
    compute_shifted_spectrum,
)
from src.propagation import angular_spectrum_propagate


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/report_figures"
OUT.mkdir(parents=True, exist_ok=True)

PHASE1 = ROOT / "outputs/phase1"
PHASE3 = ROOT / "outputs/phase3"

# # Same cell ROI used in our previous analysis
# YS = slice(240, 660)
# XS = slice(280, 720)

Z_STAR = -10.0


def normalize(specimen, background):
    magnitude = np.abs(background)
    threshold = 1e-3 * np.median(magnitude)

    safe_background = np.where(
        magnitude < threshold,
        threshold * np.exp(1j * np.angle(background)),
        background,
    )
    return specimen / safe_background


def add_image(ax, data, title, cmap, limits):
    image = ax.imshow(
        data,
        cmap=cmap,
        vmin=limits[0],
        vmax=limits[1],
        interpolation="nearest",
    )
    ax.set_title(title, fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])
    return image


def save(fig, filename):
    fig.savefig(
        OUT / filename,
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(fig)
    print(f"Saved: {OUT / filename}")


def figure1():
    hologram = load_hologram(
        ROOT / "data/bg/001.png"
    )
    spectrum = compute_shifted_spectrum(hologram)

    field = np.load(
        PHASE1 / "normalized_field.npy"
    )
    amplitude = np.abs(field)
    phase = np.angle(field)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))

    # (a) Fourier sideband
    axes[0].imshow(
        np.log1p(np.abs(spectrum)),
        cmap="gray",
    )
    axes[0].add_patch(
        Circle(
            (208, 209),
            110,
            fill=False,
            color="red",
            linewidth=1.5,
        )
    )
    axes[0].set_title(
        "(a) Selected Fourier sideband",
        fontsize=10,
    )
    axes[0].set_xticks([])
    axes[0].set_yticks([])

    # (b) Normalized amplitude
    add_image(
        axes[1],
        amplitude,
        "(b) Normalized amplitude",
        "gray",
        np.percentile(amplitude, [1, 99]),
    )

    # (c) Normalized phase
    add_image(
        axes[2],
        phase,
        "(c) Normalized phase",
        "twilight",
        np.percentile(phase, [1, 99]),
    )

    fig.tight_layout(w_pad=1.0)
    save(fig, "figure1_field_retrieval.png")


def figure2():
    specimen = np.load(
        PHASE1 / "specimen_field_raw.npy"
    )
    background = np.load(
        PHASE1 / "background_field_raw.npy"
    )

    parameters = {
        "pixel_pitch": CONFIG.object_pixel_pitch,
        "wavelength": CONFIG.wavelength,
        "refractive_index": CONFIG.refractive_index,
    }

    # Six representative focal planes
    z_values = [-10, -6, -2, 2, 6, 10]

    # Use one common display scale for all six images
    amplitude_stack = []

    for z_um in z_values:
        specimen_z = angular_spectrum_propagate(
            specimen,
            z=z_um * 1e-6,
            **parameters,
        )
        background_z = angular_spectrum_propagate(
            background,
            z=z_um * 1e-6,
            **parameters,
        )

        field_z = normalize(specimen_z, background_z)
        amplitude_stack.append(np.abs(field_z))

    all_values = np.concatenate(
        [img.ravel() for img in amplitude_stack]
    )
    limits = np.percentile(all_values, [1, 99])

    fig, axes = plt.subplots(2, 3, figsize=(12, 8))

    for ax, z_um, amplitude in zip(axes.flat, z_values, amplitude_stack):
        label = f"z = {z_um:+d} um"
        if z_um == Z_STAR:
            label += " (selected)"

        add_image(
            ax,
            amplitude,
            label,
            "gray",
            limits,
        )

    fig.tight_layout(w_pad=1.0, h_pad=1.0)
    save(fig, "figure2_numerical_refocusing.png")


def figure3():
    brightfield = np.load(
        PHASE3 / "brightfield_intensity.npy"
    )

    phase_contrast = np.load(
        PHASE3 / "phase_contrast_intensity.npy"
    )

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8))

    add_image(
        axes[0],
        brightfield,
        "(a) Brightfield",
        "Blues",
        np.percentile(brightfield, [1, 99]),
    )

    add_image(
        axes[1],
        phase_contrast,
        "(b) Ideal phase contrast",
        "Blues",
        np.percentile(phase_contrast, [1, 99]),
    )

    fig.tight_layout(w_pad=1.0)
    save(fig, "figure3_imaging_comparison.png")

def main():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.linewidth": 0.6,
    })

    figure1()
    figure2()
    figure3()

    print("\nStep 5.4: Figures exported")


if __name__ == "__main__":
    main()
