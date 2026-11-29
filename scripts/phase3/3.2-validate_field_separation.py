# Step 3.2 Seperate Unscattered / Scattered
# Validation on contrast.py

from pathlib import Path

import numpy as np

from src.contrast import separate_fields


ROOT = Path(__file__).resolve().parents[2]
FIELD_PATH = ROOT / "outputs/phase3/focused_field.npy"


def main():
    field = np.load(FIELD_PATH)

    unscattered, scattered = separate_fields(field)

    reconstructed = unscattered + scattered

    error = (
        np.linalg.norm(reconstructed - field)
        / np.linalg.norm(field)
    )

    scattered_mean = np.mean(scattered)

    print("Field Separation")
    print("-" * 50)
    print(f"Field shape: {field.shape}")
    print(f"Unscattered amplitude: {abs(unscattered):.6f}")
    print(f"Unscattered phase: {np.angle(unscattered):.6f} rad")
    print(f"Scattered mean magnitude: {abs(scattered_mean):.6e}")
    print(f"Reconstruction error: {error:.6e}")

    assert np.all(np.isfinite(scattered))
    assert error < 1e-10
    assert abs(scattered_mean) < 1e-10

    print("\nStep 3.2: PASS")


if __name__ == "__main__":
    main()
