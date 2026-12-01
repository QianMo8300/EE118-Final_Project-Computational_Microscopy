import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.config import CONFIG
from src.holography import (
    load_hologram,
    compute_shifted_spectrum,
    reconstruct_field_from_sideband,
)
from src.propagation import angular_spectrum_propagate
from src.contrast import separate_fields


def detect_sideband(hologram):
    """Find the carrier peak in the upper-left Fourier sideband."""
    # Calculate Fourier Spectrum
    spectrum = compute_shifted_spectrum(hologram)
    magnitude = np.abs(spectrum)

    ny, nx = hologram.shape

    # Search region on the top left
    x0, x1 = int(120 * nx / 976), int(300 * nx / 976)
    y0, y1 = int(120 * ny / 976), int(300 * ny / 976)

    region = magnitude[y0:y1, x0:x1]

    # Find the brightest pixel.
    py_local, px_local = np.unravel_index(
        np.argmax(region), region.shape
    )

    return (int(x0 + px_local), int(y0 + py_local))


def normalize_fields(specimen, background):
    ''' Return the normalized field and the number of protected background pixel applied '''
    if specimen.shape != background.shape:
        raise ValueError("Specimen/background shape mismatch")

    magnitude = np.abs(background)
    threshold = 1e-3 * np.median(magnitude)

    safe_background = np.where(
        magnitude < threshold,
        threshold * np.exp(1j * np.angle(background)),
        background,
    )

    protected = int(np.count_nonzero(magnitude < threshold))
    return specimen / safe_background, protected


def display_limits(image):
    return np.percentile(image, [1, 99])


def save_pair(a, b, title_a, title_b, output,
              cmap_a="gray", cmap_b="twilight",
              limits_a=None, limits_b=None):
    ''' Draw two images in row'''

    if limits_a is None:
        limits_a = display_limits(a)
    if limits_b is None:
        limits_b = display_limits(b)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for ax, image, title, cmap, limits in [
        (axes[0], a, title_a, cmap_a, limits_a),
        (axes[1], b, title_b, cmap_b, limits_b),
    ]:
        im = ax.imshow(
            image,
            cmap=cmap,
            vmin=limits[0],
            vmax=limits[1],
        )
        ax.set_title(title)
        ax.set_xlabel("x (pixels)")
        ax.set_ylabel("y (pixels)")
        fig.colorbar(im, ax=ax, shrink=0.8)

    fig.tight_layout()
    fig.savefig(output, dpi=200)
    plt.close(fig)


def save_sideband_diagnostic(hologram, center, radius, output):
    ''' Visualize the selected sideband '''
    spectrum = compute_shifted_spectrum(hologram)
    log_magnitude = np.log1p(np.abs(spectrum))

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.imshow(log_magnitude, cmap="gray")

    circle = plt.Circle(
        center,
        radius,
        edgecolor="red",
        facecolor="none",
        linewidth=1.8,
    )
    ax.add_patch(circle)
    ax.plot(center[0], center[1], "r+")

    ax.set_title("Selected Fourier Sideband")
    ax.set_xlabel("kx (FFT pixels)")
    ax.set_ylabel("ky (FFT pixels)")
    fig.tight_layout()
    fig.savefig(output, dpi=200)
    plt.close(fig)


def propagate_pair(specimen, background, z_um, parameters):
    ''' Propagate the field to a distance of z '''
    z = float(z_um) * 1e-6

    specimen_z = angular_spectrum_propagate(
        specimen, z=z, **parameters
    )
    background_z = angular_spectrum_propagate(
        background, z=z, **parameters
    )

    return normalize_fields(specimen_z, background_z)


def save_z_scan(
    specimen,
    background,
    parameters,
    output_dir,
    z_start=-10.0,
    z_end=10.0,
    z_step=1.0,
):
    """Save amplitude and phase Z-scans over a specified range."""

    if z_step <= 0 or z_end < z_start:
        raise ValueError("Invalid Z-scan range or step")

    # Include the final depth, avoiding floating-point drift
    n_steps = int(round((z_end - z_start) / z_step))
    z_values = z_start + np.arange(n_steps + 1) * z_step

    if len(z_values) > 100:
        raise ValueError("Too many Z-scan planes")

    amplitudes = []
    phases = []

    for z_um in z_values:
        normalized, _ = propagate_pair(
            specimen, background, float(z_um), parameters
        )

        if not np.all(np.isfinite(normalized)):
            raise ValueError(f"Non-finite field at z={z_um}")

        # Full-field images, no spatial cropping
        amplitudes.append(np.abs(normalized))
        phases.append(np.angle(normalized))

    # Same display scale for every plane within each mode
    amplitude_values = np.concatenate(
        [a.ravel() for a in amplitudes]
    )
    phase_values = np.concatenate(
        [p.ravel() for p in phases]
    )

    amp_limits = np.percentile(amplitude_values, [1, 99])
    phase_limits = np.percentile(phase_values, [1, 99])

    for images, limits, cmap, name in [
        (amplitudes, amp_limits, "gray", "amplitude"),
        (phases, phase_limits, "twilight", "phase"),
    ]:
        ncols = 3
        nrows = int(np.ceil(len(z_values) / ncols))

        fig, axes = plt.subplots(
            nrows, ncols,
            figsize=(12, 4 * nrows),
            squeeze=False,
        )

        for ax, z_um, image in zip(
            axes.flat, z_values, images
        ):
            ax.imshow(
                image,
                cmap=cmap,
                vmin=limits[0],
                vmax=limits[1],
            )
            ax.set_title(f"z = {z_um:+.2f} um")
            ax.axis("off")

        # Hide unused panels
        for ax in axes.flat[len(z_values):]:
            ax.axis("off")

        fig.suptitle(
            f"{name.title()} Z-scan",
            fontsize=16,
        )
        fig.tight_layout(rect=[0, 0, 1, 0.98])

        fig.savefig(
            output_dir / f"phase2_z_scan_{name}.png",
            dpi=200,
            bbox_inches="tight",
        )
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="EE118 Computational Microscopy Pipeline"
    )
    parser.add_argument("--specimen", required=True)
    parser.add_argument("--background", required=True)
    parser.add_argument("--z", type=float, default=-10.0)
    parser.add_argument("--z-scan-start", type=float, default=-10.0)
    parser.add_argument("--z-scan-end", type=float, default=10.0)
    parser.add_argument("--z-scan-step", type=float, default=1.0)
    parser.add_argument("--output", default="results/final")
    parser.add_argument("--radius", type=int, default=None)
    parser.add_argument("--sideband-x", type=int, default=None)
    parser.add_argument("--sideband-y", type=int, default=None)
    parser.add_argument(
        "--skip-z-scan", action="store_true",
        help="Skip the 21-plane overview when rerunning"
    )

    args = parser.parse_args()

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    specimen_hologram = load_hologram(args.specimen)
    background_hologram = load_hologram(args.background)

    if specimen_hologram.shape != background_hologram.shape:
        raise ValueError("Specimen/background images have different sizes")

    ny, nx = specimen_hologram.shape

    if (args.sideband_x is None) != (args.sideband_y is None):
        parser.error("Specify both --sideband-x and --sideband-y")

    if args.sideband_x is not None:
        center = (args.sideband_x, args.sideband_y)
    else:
        center = detect_sideband(background_hologram)

    radius = args.radius
    # if radius is None:
    #     radius = max(1, round(110 * min(nx, ny) / 976))

    # 11.30: Change the value of radius based onn k vectors calculation 
    if radius is None:
        k_max = CONFIG.max_transverse_wavenumber
        delta_k = (
            2 * np.pi /
            (min(nx, ny) * CONFIG.object_pixel_pitch)
        )
        radius = round(k_max / delta_k)

    px, py = center
    distance_to_dc = np.hypot(
        px - nx // 2, py - ny // 2
    )
    distance_to_border = min(
        px, py, nx - 1 - px, ny - 1 - py
    )

    if radius <= 0 or radius >= min(
        distance_to_dc, distance_to_border
    ):
        raise ValueError(
            "Invalid sideband radius: filter overlaps DC "
            "or extends beyond the Fourier array"
        )

    print(f"Image shape: {specimen_hologram.shape}")
    print(f"Shared sideband center (x,y): {center}")
    print(f"Sideband radius: {radius} FFT pixels")

    save_sideband_diagnostic(
        background_hologram,
        center,
        radius,
        output_dir / "phase1_fourier_sideband.png",
    )

    specimen, *_ = reconstruct_field_from_sideband(
        specimen_hologram, center, radius
    )
    background, *_ = reconstruct_field_from_sideband(
        background_hologram, center, radius
    )

    normalized_z0, protected_z0 = normalize_fields(
        specimen, background
    )

    save_pair(
        np.abs(normalized_z0),
        np.angle(normalized_z0),
        "Normalized Amplitude at z = 0",
        "Normalized Phase at z = 0",
        output_dir / "phase1_reconstructed_field.png",
    )

    parameters = {
        "pixel_pitch": CONFIG.object_pixel_pitch,
        "wavelength": CONFIG.wavelength,
        "refractive_index": CONFIG.refractive_index,
    }

    if not args.skip_z_scan:
        save_z_scan(
            specimen,
            background,
            parameters,
            output_dir,
            z_start=args.z_scan_start,
            z_end=args.z_scan_end,
            z_step=args.z_scan_step,
        )
        print("Saved amplitude and phase Z-scans")

    focused, protected_focus = propagate_pair(
        specimen, background, args.z, parameters
    )

    brightfield = np.abs(focused) ** 2

    unscattered, scattered = separate_fields(focused)
    phase_contrast_field = 1j * unscattered + scattered
    phase_contrast = np.abs(phase_contrast_field) ** 2

    for name, array in [
        ("focused", focused),
        ("brightfield", brightfield),
        ("phase_contrast", phase_contrast),
    ]:
        if not np.all(np.isfinite(array)):
            raise ValueError(f"Non-finite values in {name}")

    np.save(output_dir / "focused_field.npy", focused)
    np.save(output_dir / "brightfield_intensity.npy", brightfield)
    np.save(output_dir / "phase_contrast_intensity.npy",
            phase_contrast)

    save_pair(
        brightfield,
        phase_contrast,
        "Brightfield",
        "Ideal Phase Contrast",
        output_dir / "phase3_brightfield_vs_phase_contrast.png",
        cmap_a="Blues",
        cmap_b="Blues",
    )

    metadata = {
        "specimen": str(args.specimen),
        "background": str(args.background),
        "shape": [int(ny), int(nx)],
        "sideband_center_xy": list(center),
        "sideband_radius_pixels": radius,
        "selected_z_um": args.z,
        "object_pixel_pitch_m": CONFIG.object_pixel_pitch,
        "protected_background_pixels_z0": protected_z0,
        "protected_background_pixels_at_focus": protected_focus,
        "phase_plate_shift_rad": float(np.pi / 2),
        "unscattered_model": "DC complex mean",
    }

    with open(output_dir / "run_parameters.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"Selected focal plane: {args.z:+.2f} um")
    print(f"Protected pixels at z=0: {protected_z0}")
    print(f"Protected pixels at focus: {protected_focus}")
    print(f"Saved results to: {output_dir}")
    print("Pipeline numerical checks: PASS")


if __name__ == "__main__":
    main()
