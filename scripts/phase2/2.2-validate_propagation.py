# Step 2.2 Angular Spectrum Propagator
# Validate if our prpagation.py is correct

from pathlib import Path

import numpy as np

from src.config import CONFIG
from src.propagation import angular_spectrum_propagate


ROOT = Path(__file__).resolve().parents[2]
OUTPUTS_DIR = ROOT / "outputs" / "phase1"


def relative_error(reference, result):
    numerator = np.linalg.norm(result - reference)
    denominator = np.linalg.norm(reference)
    return numerator / denominator


def test_field(name, field):
    parameters = {
        "pixel_pitch": CONFIG.object_pixel_pitch,
        "wavelength": CONFIG.wavelength,
        "refractive_index": CONFIG.refractive_index,
    }

    # Test 1: zero-distance propagation
    field_z0 = angular_spectrum_propagate(
        field, z=0.0, **parameters
    )

    zero_error = relative_error(field, field_z0)

    # Test 2: propagate forward and backward
    distance = 5e-6

    field_forward = angular_spectrum_propagate(
        field, z=distance, **parameters
    )

    field_roundtrip = angular_spectrum_propagate(
        field_forward, z=-distance, **parameters
    )

    roundtrip_error = relative_error(field, field_roundtrip)

    # Test 3: total discrete field energy
    energy_before = np.sum(np.abs(field) ** 2)
    energy_after = np.sum(np.abs(field_forward) ** 2)

    energy_error = abs(energy_after - energy_before) / energy_before

    print(f"\n{name}")
    print("-" * 50)
    print(f"Field shape:          {field.shape}")
    print(f"Zero-distance error:  {zero_error:.6e}")
    print(f"Round-trip error:     {roundtrip_error:.6e}")
    print(f"Energy error:         {energy_error:.6e}")

    # The Phase 1 fields have propagating-only Fourier support.
    tolerance = 1e-10

    assert zero_error < tolerance
    assert roundtrip_error < tolerance
    assert energy_error < tolerance


def main():
    specimen = np.load(
        OUTPUTS_DIR / "specimen_field_raw.npy"
    )

    background = np.load(
        OUTPUTS_DIR / "background_field_raw.npy"
    )

    test_field("Specimen Field", specimen)
    test_field("Background Field", background)

    print("\nStep 2.2: PASS")


if __name__ == "__main__":
    main()
