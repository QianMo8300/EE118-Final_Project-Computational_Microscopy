from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class OpticalConfig:
    # Acquisition parameters
    wavelength: float = 532e-9
    refractive_index: float = 1.337
    numerical_aperture: float = 1.20
    magnification: float = 58.33
    camera_pixel_pitch: float = 4.8e-6

    # Original hologram dimensions
    image_height: int = 976
    image_width: int = 976

    @property
    def object_pixel_pitch(self) -> float:
        return self.camera_pixel_pitch / self.magnification

    @property
    def wavenumber(self) -> float:
        return 2 * np.pi * self.refractive_index / self.wavelength

    @property
    def max_transverse_wavenumber(self) -> float:
        return 2 * np.pi * self.numerical_aperture / self.wavelength


CONFIG = OpticalConfig()


if __name__ == "__main__":
    print("Optical Parameters")
    print("-" * 45)
    print(f"Wavelength:          {CONFIG.wavelength * 1e9:.1f} nm")
    print(f"Refractive index:    {CONFIG.refractive_index}")
    print(f"Detection NA:        {CONFIG.numerical_aperture}")
    print(f"Magnification:       {CONFIG.magnification}x")
    print(f"Camera pixel pitch:  {CONFIG.camera_pixel_pitch * 1e6:.2f} um")
    print(f"Object pixel pitch:  {CONFIG.object_pixel_pitch * 1e6:.5f} um")
    print(f"Medium wavenumber:   {CONFIG.wavenumber:.5e} rad/m")
    print(f"Maximum transverse k:{CONFIG.max_transverse_wavenumber:.5e} rad/m")
