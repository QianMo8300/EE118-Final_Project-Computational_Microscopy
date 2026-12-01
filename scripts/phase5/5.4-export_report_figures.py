from pathlib import Path
import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle

from src.holography import (
    load_hologram,
    compute_shifted_spectrum,
    reconstruct_field_from_sideband,
)
from src.config import CONFIG
from run_pipeline import normalize_fields, propagate_pair


ROOT = Path(__file__).resolve().parents[2]

# Use the latest unified pipeline results
PIPELINE = ROOT / "results/first"
OUT = ROOT / "results/report_figures"
OUT.mkdir(parents=True, exist_ok=True)

Z_STAR = -2.0
Z_VALUES = [-10.0, -2.0, 6.0, 10.0]


def save(fig, filename):
    path = OUT / filename
    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(fig)
    print(f"Saved: {path}")


def show_image(ax, image, title, cmap, limits):
    ax.imshow(
        image,
        cmap=cmap,
        vmin=limits[0],
        vmax=limits[1],
        interpolation="nearest",
    )
    ax.set_title(title, fontsize=10)
    ax.axis("off")


def load_reconstruction():
    # Read the actual parameters used by run_pipeline.py
    with open(PIPELINE / "run_parameters.json") as f:
        metadata = json.load(f)

    z = float(metadata["selected_z_um"])
    if not np.isclose(z, Z_STAR):
        raise ValueError(
            f"Pipeline results use z={z} um, "
            f"but the report requires z={Z_STAR} um."
        )

    radius = int(metadata["sideband_radius_pixels"])
    center = tuple(metadata["sideband_center_xy"])

    print(f"Report focal plane: {z:+.2f} um")
    print(f"Sideband center: {center}")
    print(f"Sideband radius: {radius} FFT pixels")

    specimen_hologram = load_hologram(
        ROOT / "data/000000/001.png"
    )
    background_hologram = load_hologram(
        ROOT / "data/bg/001.png"
    )

    specimen, *_ = reconstruct_field_from_sideband(
        specimen_hologram, center, radius
    )
    background, *_ = reconstruct_field_from_sideband(
        background_hologram, center, radius
    )

    return specimen, background, background_hologram, center, radius


def figure1(specimen, background, hologram, center, radius):
    normalized, _ = normalize_fields(specimen, background)

    amplitude = np.abs(normalized)
    phase = np.angle(normalized)

    spectrum = compute_shifted_spectrum(hologram)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))

    axes[0].imshow(
        np.log1p(np.abs(spectrum)),
        cmap="gray",
    )
    axes[0].add_patch(
        Circle(
            center,
            radius,
            fill=False,
            edgecolor="red",
            linewidth=1.5,
        )
    )
    axes[0].set_title(
        "(a) Selected Fourier sideband",
        fontsize=10,
    )
    axes[0].axis("off")

    show_image(
        axes[1],
        amplitude,
        "(b) Normalized amplitude",
        "gray",
        np.percentile(amplitude, [1, 99]),
    )

    show_image(
        axes[2],
        phase,
        "(c) Normalized phase",
        "twilight",
        np.percentile(phase, [1, 99]),
    )

    fig.tight_layout(w_pad=1.0)
    save(fig, "figure1_field_retrieval.png")


def figure2(specimen, background):
    parameters = {
        "pixel_pitch": CONFIG.object_pixel_pitch,
        "wavelength": CONFIG.wavelength,
        "refractive_index": CONFIG.refractive_index,
    }

    amplitudes = []
    phases = []

    for z in Z_VALUES:
        field, _ = propagate_pair(
            specimen, background, z, parameters
        )

        amplitudes.append(np.abs(field))
        phases.append(np.angle(field))

    # Shared amplitude scale across all depths
    amp_limits = np.percentile(
        np.concatenate([a.ravel() for a in amplitudes]),
        [1, 99],
    )

    # Shared phase scale across all depths
    phase_limits = np.percentile(
        np.concatenate([p.ravel() for p in phases]),
        [1, 99],
    )

    fig, axes = plt.subplots(
        2, 4,
        figsize=(14, 7.2),
    )

    # First row: amplitude
    for col, (z, amplitude) in enumerate(
        zip(Z_VALUES, amplitudes)
    ):
        title = f"z = {z:+.0f} um"
        if z == Z_STAR:
            title += " (selected)"

        show_image(
            axes[0, col],
            amplitude,
            title,
            "gray",
            amp_limits,
        )

    # Second row: phase
    for col, (z, phase) in enumerate(
        zip(Z_VALUES, phases)
    ):
        # title = f"z = {z:+.0f} um"
        # if z == Z_STAR:
        #     title += " (selected)"

        show_image(
            axes[1, col],
            phase,
            "",
            "twilight",
            phase_limits,
        )

    axes[0, 0].set_ylabel("Amplitude", fontsize=11)
    axes[1, 0].set_ylabel("Phase", fontsize=11)

    fig.tight_layout(w_pad=0.5, h_pad=0.8)
    save(fig, "figure2_numerical_refocusing.png")


def figure3():
    # Read newly generated data at z = -2 um
    focused = np.load(
        PIPELINE / "focused_field.npy"
    )
    brightfield = np.load(
        PIPELINE / "brightfield_intensity.npy"
    )
    phase_contrast = np.load(
        PIPELINE / "phase_contrast_intensity.npy"
    )

    # Verify that brightfield corresponds to saved field
    if not np.allclose(
        brightfield,
        np.abs(focused) ** 2,
        rtol=1e-8,
        atol=1e-10,
    ):
        raise ValueError(
            "Brightfield does not match the saved focused field."
        )

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8))

    show_image(
        axes[0],
        brightfield,
        "(a) Brightfield",
        "Blues",
        np.percentile(brightfield, [1, 99]),
    )

    show_image(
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

    specimen, background, hologram, center, radius = (
        load_reconstruction()
    )

    figure1(
        specimen, background, hologram, center, radius
    )
    figure2(specimen, background)
    figure3()

    print("\nAll three report figures generated successfully.")


if __name__ == "__main__":
    main()
