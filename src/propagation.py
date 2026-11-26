# Step 2.1 Spatial Frequency Grid & Sampling Validation
# The first function create the frequency grid fx, fy
# The second function calculate kx, ky from frequency grid
# Then calculate kz and whether it is a propagating wave or a evanescent wave. 

# Step 2.2 Angular Spectrum Propagator


import numpy as np


def spatial_frequency_grid(shape, pixel_pitch):
    """
    Construct the unshifted spatial-frequency grid.

    Parameters
    ----------
    shape : tuple
        Field shape (height, width).
    pixel_pitch : float
        Object-plane pixel spacing in meters.

    Returns
    -------
    fx, fy : ndarray
        Spatial-frequency grids in cycles/meter.
    """
    ny, nx = shape

    fx_1d = np.fft.fftfreq(nx, d=pixel_pitch)
    fy_1d = np.fft.fftfreq(ny, d=pixel_pitch)

    fx, fy = np.meshgrid(fx_1d, fy_1d)

    return fx, fy


def wavevector_grid(shape, pixel_pitch, wavelength, refractive_index):
    """
    Construct wavevector components in radians/meter.
    """
    fx, fy = spatial_frequency_grid(shape, pixel_pitch)

    kx = 2 * np.pi * fx
    ky = 2 * np.pi * fy

    k = 2 * np.pi * refractive_index / wavelength

    transverse_squared = kx**2 + ky**2

    # Propagating components have real kz.
    propagating = transverse_squared <= k**2

    kz = np.sqrt(
        np.maximum(k**2 - transverse_squared, 0.0)
    )

    return kx, ky, kz, propagating


def angular_spectrum_propagate(
    field,
    z,
    pixel_pitch,
    wavelength,
    refractive_index,
):
    """
    Propagate a complex field by distance z using angular spectrum.

    Parameters
    ----------
    field : ndarray
        2D complex field at the reference plane.
    z : float
        Propagation distance in meters.
    pixel_pitch : float
        Object-plane sampling pitch in meters.
    wavelength : float
        Vacuum wavelength in meters.
    refractive_index : float
        Refractive index of the propagation medium.

    Returns
    -------
    propagated : ndarray
        Complex field after propagation.
    """
    if field.ndim != 2:
        raise ValueError("Field must be a 2D array")

    _, _, kz, propagating = wavevector_grid(
        field.shape,
        pixel_pitch,
        wavelength,
        refractive_index,
    )

    spectrum = np.fft.fft2(field)

    # Only retain propagating components.
    transfer_function = np.zeros(field.shape, dtype=np.complex128)

    transfer_function[propagating] = np.exp(
        1j * kz[propagating] * z
    )

    propagated_spectrum = spectrum * transfer_function

    propagated = np.fft.ifft2(propagated_spectrum)

    return propagated
