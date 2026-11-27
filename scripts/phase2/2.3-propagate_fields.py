# Step 2.3 Specimen / Background Propagation
# Propagate specimen and background light to a distance of z. 

from pathlib import Path

import numpy as np

from src.config import CONFIG
from src.propagation import angular_spectrum_propagate


ROOT = Path(__file__).resolve().parents[2]
INPUT_DIR = ROOT / "outputs" / "phase1"
OUTPUT_DIR = ROOT / "outputs" / "phase2"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    # Load raw fields reconstructed in Phase 1
    specimen = np.load(
        INPUT_DIR / "specimen_field_raw.npy"
    )
    background = np.load(
        INPUT_DIR / "background_field_raw.npy"
    )

    if specimen.shape != background.shape:
        raise ValueError("Specimen/background shapes do not match")

    # Example propagation distance: +5 micrometers
    z_um = 5.0
    z = z_um * 1e-6

    parameters = {
        "pixel_pitch": CONFIG.object_pixel_pitch,
        "wavelength": CONFIG.wavelength,
        "refractive_index": CONFIG.refractive_index,
    }

    # Propagate specimen and background separately
    specimen_z = angular_spectrum_propagate(
        specimen, z=z, **parameters
    )

    background_z = angular_spectrum_propagate(
        background, z=z, **parameters
    )

    # Save complex fields, not just amplitude images
    np.save(
        OUTPUT_DIR / "specimen_z_plus5um.npy",
        specimen_z,
    )

    np.save(
        OUTPUT_DIR / "background_z_plus5um.npy",
        background_z,
    )

    # Verify both propagated fields are valid
    assert specimen_z.shape == specimen.shape
    assert background_z.shape == background.shape
    assert np.all(np.isfinite(specimen_z))
    assert np.all(np.isfinite(background_z))

    # Quantify how much each field changed after propagation
    # ：\[\boxed{\text{Relative Change}=\frac{\|U(z)-U(0)\|_2}{\|U(0)\|_2}}\]
    
    specimen_change = (
        np.linalg.norm(specimen_z - specimen)
        / np.linalg.norm(specimen)
    )

    background_change = (
        np.linalg.norm(background_z - background)
        / np.linalg.norm(background)
    )

    print(f"Propagation distance: {z_um:+.2f} um")
    print(f"Specimen shape: {specimen_z.shape}")
    print(f"Background shape: {background_z.shape}")
    print(f"Specimen relative change: {specimen_change:.6e}")
    print(f"Background relative change: {background_change:.6e}")

    print("\nSaved propagated complex fields")
    print("Step 2.3: PASS")


if __name__ == "__main__":
    main()
