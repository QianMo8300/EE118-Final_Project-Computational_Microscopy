from pathlib import Path

import numpy as np

from src.config import CONFIG
from src.propagation import angular_spectrum_propagate


ROOT = Path(__file__).resolve().parents[2]
PHASE1 = ROOT / "outputs/phase1"
PHASE3 = ROOT / "outputs/phase3"

Z_STAR = -10e-6


def relative_error(reference, result):
    return np.linalg.norm(result - reference) / np.linalg.norm(reference)


def main():
    specimen = np.load(PHASE1 / "specimen_field_raw.npy")
    background = np.load(PHASE1 / "background_field_raw.npy")

    focused = np.load(PHASE3 / "focused_field.npy")
    brightfield = np.load(PHASE3 / "brightfield_intensity.npy")
    phase_contrast = np.load(
        PHASE3 / "phase_contrast_intensity.npy"
    )

    parameters = {
        "pixel_pitch": CONFIG.object_pixel_pitch,
        "wavelength": CONFIG.wavelength,
        "refractive_index": CONFIG.refractive_index,
    }

    # Reproduce the fields at the selected focal plane
    specimen_z = angular_spectrum_propagate(
        specimen, z=Z_STAR, **parameters
    )
    background_z = angular_spectrum_propagate(
        background, z=Z_STAR, **parameters
    )

    background_amplitude = np.abs(background_z)
    threshold = 1e-3 * np.median(background_amplitude)

    safe_background = np.where(
        background_amplitude < threshold,
        threshold * np.exp(1j * np.angle(background_z)),
        background_z,
    )

    reconstructed = specimen_z / safe_background

    print("1. Reconstruction Consistency")
    print("-" * 55)
    print(f"Focused field error: {relative_error(focused, reconstructed):.6e}")
    print(f"Brightfield error: {relative_error(brightfield, np.abs(focused)**2):.6e}")

    print("\n2. Background Division Diagnostics")
    print("-" * 55)
    print(f"Background amplitude minimum: {background_amplitude.min():.6e}")
    print(f"Background amplitude median:  {np.median(background_amplitude):.6e}")
    print(f"Division threshold:          {threshold:.6e}")
    print(f"Protected pixels:            {np.count_nonzero(background_amplitude < threshold)}")

    peak_y, peak_x = np.unravel_index(
        np.argmax(brightfield), brightfield.shape
    )

    print(f"Brightfield maximum location: (x={peak_x}, y={peak_y})")
    print(f"Brightfield maximum:          {brightfield[peak_y, peak_x]:.6f}")
    print(f"Specimen amplitude at peak:   {abs(specimen_z[peak_y, peak_x]):.6e}")
    print(f"Background amplitude at peak: {background_amplitude[peak_y, peak_x]:.6e}")

    for limit in [10, 100, 1000]:
        count = np.count_nonzero(brightfield > limit)
        print(f"Pixels with intensity > {limit}: {count}")

    # Central cell region
    ys = slice(240, 660)
    xs = slice(280, 720)

    bf_roi = brightfield[ys, xs]
    pc_roi = phase_contrast[ys, xs]

    print("\n3. Central ROI Statistics")
    print("-" * 55)
    print(f"ROI brightfield P1-P99: {np.percentile(bf_roi, [1, 99])}")
    print(f"ROI phase contrast P1-P99: {np.percentile(pc_roi, [1, 99])}")
    print(f"ROI brightfield maximum: {bf_roi.max():.6f}")
    print(f"ROI phase contrast maximum: {pc_roi.max():.6f}")

    # Verify phase-contrast implementation
    unscattered = np.mean(focused)
    scattered = focused - unscattered

    predicted_pc = np.abs(1j * unscattered + scattered)**2
    pc_error = relative_error(phase_contrast, predicted_pc)

    print("\n4. Phase Contrast Consistency")
    print("-" * 55)
    print(f"Phase contrast intensity error: {pc_error:.6e}")
    print(f"Unscattered amplitude: {abs(unscattered):.6f}")
    print(f"Unscattered phase: {np.angle(unscattered):.6f} rad")

    assert np.all(np.isfinite(reconstructed))
    assert np.all(np.isfinite(brightfield))
    assert np.all(np.isfinite(phase_contrast))
    assert relative_error(focused, reconstructed) < 1e-10
    assert relative_error(brightfield, np.abs(focused)**2) < 1e-10
    assert pc_error < 1e-10

    print("\nNumerical consistency checks: PASS")


if __name__ == "__main__":
    main()
