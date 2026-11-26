# Step 2.1 Spatial Frequency Grid & Sampling Validation
# Validate if our prpagation.py is correct (clearly it is since it is written by ChatGPT)


import numpy as np

from src.config import CONFIG
from src.propagation import spatial_frequency_grid, wavevector_grid


def main():
    shape = (CONFIG.image_height, CONFIG.image_width)
    dx = CONFIG.object_pixel_pitch

    fx, fy = spatial_frequency_grid(shape, dx)

    kx, ky, kz, propagating = wavevector_grid(
        shape,
        dx,
        CONFIG.wavelength,
        CONFIG.refractive_index,
    )

    frequency_spacing = 1 / (shape[1] * dx)
    nyquist_frequency = 1 / (2 * dx)

    print("Spatial Sampling")
    print("-" * 50)
    print(f"Field shape:          {shape}")
    print(f"Pixel pitch:          {dx * 1e6:.5f} um")
    print(f"Frequency spacing:    {frequency_spacing:.4e} cycles/m")
    print(f"Nyquist frequency:    {nyquist_frequency:.4e} cycles/m")

    print("\nWavevector")
    print("-" * 50)
    print(f"Medium wavenumber:    {CONFIG.wavenumber:.4e} rad/m")
    print(f"Maximum transverse k: {CONFIG.max_transverse_wavenumber:.4e} rad/m")
    print(f"Propagating fraction: {np.mean(propagating):.4f}")

    assert fx.shape == fy.shape == shape
    assert kx.shape == ky.shape == kz.shape == shape
    assert np.isclose(fx[0, 0], 0.0)
    assert np.isclose(fy[0, 0], 0.0)
    assert np.isclose(kz[0, 0], CONFIG.wavenumber)

    # Verify Fourier sampling supports the detection NA.
    assert nyquist_frequency >= (
        CONFIG.numerical_aperture / CONFIG.wavelength
    )

    print("\nStep 2.1: PASS")


if __name__ == "__main__":
    main()
