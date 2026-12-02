# EE118 Final Project: Computational Microscopy

**UC Berkeley | EE118/218A | Fall 2026**

## Quick Start: Run the Complete Pipeline

From the project root directory, install the required Python packages:

```bash
python -m pip install -r requirements.txt
```

Then run the complete reconstruction pipeline:

```bash
python run_pipeline.py \
  --specimen data/000000/001.png \
  --background data/bg/001.png \
  --z -2 \
  --output results/first
```

This command performs:

1. Part 1: Fourier sideband detection, complex field retrieval, and background normalization.
2. Part 2: Numerical refocusing and amplitude/phase Z-scans.
3. Part 3: Brightfield and ideal phase-contrast imaging.

The default Z-scan covers −10 to +10 µm with a step size of 1 µm. The selected focal plane for the original dataset is **z = −2 µm**.

The Fourier mask radius is automatically calculated using the microscope's optical parameters.

Generated images, numerical arrays, and reconstruction parameters are saved in `results/first/`.

---

## 1. Project Overview

This project reconstructs complex optical fields from experimentally acquired off-axis holograms and simulates different microscopy imaging modes.

The reconstruction pipeline includes:

1. Part 1: Complex field retrieval using Fourier sideband filtering.
2. Part 1: Background normalization of the reconstructed field.
3. Part 2: Numerical refocusing using the angular spectrum method.
4. Part 3: Brightfield image formation.
5. Part 3: Ideal phase-contrast image simulation.

The implementation covers Parts 1–3 of the EE118/218A Term Project. Synthetic aperture reconstruction (Part 4) is not included.

## 2. Requirements

The project was developed and tested with Python 3.14.7.

Required Python packages:

- NumPy
- SciPy
- Matplotlib
- Pillow

All dependencies are listed in `requirements.txt`.

### Installation

Create a virtual environment from the project root:

```bash
python3 -m venv .venv
```

Activate the environment.

**macOS / Linux:**

```bash
source .venv/bin/activate
```

**Windows:**

```powershell
.venv\Scripts\Activate.ps1
```

Install the required packages:

```bash
python -m pip install -r requirements.txt
```

All commands in this README should be executed from the project root directory.

## 3. Input Data

The pipeline accepts a matched pair of specimen and background holograms.

Each hologram should be a two-dimensional grayscale PNG image acquired under the same illumination condition.

Example directory structure:

```text
data/
├── 000000/
│   └── 001.png
└── bg/
    └── 001.png
```

- `data/000000/001.png`: Specimen hologram
- `data/bg/001.png`: Matching background hologram

The original dataset contains 976 × 976 pixel images.

### Microscope Parameters

The acquisition parameters are defined in `src/config.py`.

| Parameter | Value |
|---|---|
| Vacuum wavelength | 532 nm |
| Refractive index | 1.337 |
| Detection numerical aperture (NA) | 1.20 |
| Effective magnification (M) | 58.33 |
| Camera pixel pitch (p) | 4.8 µm |

The object-plane pixel pitch is calculated as

$$
\Delta x = \Delta y = \frac{p}{M}
$$

which gives approximately 0.08229 µm per pixel.

These parameters correspond to the original dataset. They must be updated when using data acquired with different microscope settings.

## 4. Running the Pipeline

The complete reconstruction can be executed using the command provided in the Quick Start section.

### Command-Line Arguments

| Argument | Description |
|---|---|
| `--specimen` | Path to the specimen hologram |
| `--background` | Path to the matching background hologram |
| `--z` | Selected propagation depth in µm (default: −10) |
| `--output` | Directory for generated results |
| `--radius` | Optional manual Fourier sideband mask radius in FFT pixels |
| `--sideband-x` | Manually specified sideband x-coordinate |
| `--sideband-y` | Manually specified sideband y-coordinate |
| `--z-scan-start` | Starting propagation depth in µm (default: −10) |
| `--z-scan-end` | Ending propagation depth in µm (default: +10) |
| `--z-scan-step` | Z-scan interval in µm (default: 1) |
| `--skip-z-scan` | Skip the depth-scan visualization |

The pipeline performs Fourier field retrieval, numerical propagation, background normalization, brightfield imaging, and ideal phase-contrast simulation.

### Running on a New Dataset

To process another pair of specimen and background holograms, specify their file paths:

```bash
python run_pipeline.py \
  --specimen data/000000/002.png \
  --background data/bg/002.png \
  --z -2 \
  --output results/new_dataset
```

The specimen and background images must have matching dimensions and correspond to the same illumination condition.

The selected focal plane may differ for a new dataset. Inspect its Z-scan images before choosing the final propagation depth.

The automatic Fourier sideband detector searches a predefined upper-left region. If the carrier peak is located elsewhere, the sideband center must be specified manually.

### Running a Custom Z-scan

For example, to examine the range from −3 to −2 µm with a step size of 0.1 µm:

```bash
python run_pipeline.py \
  --specimen data/000000/001.png \
  --background data/bg/001.png \
  --z -2 \
  --z-scan-start -3 \
  --z-scan-end -2 \
  --z-scan-step 0.1 \
  --output results/fine_focus
```

The `--z` argument specifies the focal plane used to generate the final brightfield and phase-contrast images. It does not change the range of the Z-scan.

## 5. Fourier Sideband Selection

The original holograms contain two conjugate Fourier sidebands resulting from off-axis interference.

The upper-left sideband is used consistently for both specimen and background reconstruction.

### Automatic Detection

By default, the pipeline detects a carrier peak within a predefined upper-left search region.

The same sideband center is used to reconstruct both the specimen and background fields.

The selected Fourier region is displayed in:

```text
phase1_fourier_sideband.png
```

### Fourier Mask Radius

The Fourier mask radius is calculated from the objective's numerical aperture, wavelength, and Fourier-space sampling interval.

The maximum transverse wavevector is

$$
k_{\perp,\max}=\frac{2\pi\mathrm{NA}}{\lambda_0}.
$$

The Fourier-space wavevector spacing is

$$
\Delta k=\frac{2\pi}{N\Delta x}.
$$

Therefore, for the original square hologram, the mask radius in FFT pixels is

$$
r_{\mathrm{FFT}}
=\frac{k_{\perp,\max}}{\Delta k}
=\frac{\mathrm{NA}\,N\Delta x}{\lambda_0}
\approx181.
$$

This radius represents the theoretical frequency support of the objective.

The selected mask should also be inspected in the Fourier spectrum to ensure that it does not overlap with unwanted spectral components.

### Manual Sideband Selection

For the original dataset, the upper-left sideband is located near `(208, 209)` in the shifted Fourier spectrum.

The center and radius can be specified manually if necessary:

```bash
python run_pipeline.py \
  --specimen data/000000/001.png \
  --background data/bg/001.png \
  --sideband-x 208 \
  --sideband-y 209 \
  --radius 181 \
  --z -2 \
  --output results/manual
```

The manually specified center and radius override automatic detection and radius calculation.

## 6. Numerical Refocusing

Numerical refocusing is implemented using the angular spectrum method:

$$
U(x,y,z)=
\mathcal{F}^{-1}
\left[
\mathcal{F}\{U(x,y,0)\}
e^{ik_z z}
\right]
$$

where

$$
k_z = \sqrt{k^2-k_x^2-k_y^2}
$$

and

$$
k = \frac{2\pi n}{\lambda_0}.
$$

The implementation uses the positive propagation phase convention $e^{+ik_z z}$ specified in the project instructions.

Only propagating spatial-frequency components are retained.

The specimen and background fields are propagated separately to the same depth before normalization:

$$
U_{\mathrm{norm}}(x,y,z)=
\frac{U_s(x,y,z)}{U_b(x,y,z)}.
$$

To avoid numerical instability, background values with magnitudes below a small threshold are replaced with phase-preserving values before division.

### Selecting the Focal Plane

By default, the pipeline generates amplitude and phase Z-scan images from −10 to +10 µm in 1 µm increments.

The focal plane is selected through visual inspection of the reconstructed amplitude and phase distributions.

For the original dataset, the selected plane is

$$
z^*=-2\,\mu\mathrm{m}.
$$

At this depth, the central cell cluster exhibits distinguishable boundaries and internal structures, while some of the stronger ring-like patterns observed at larger negative propagation depths are reduced.

The difference between nearby propagation planes can be subtle. The selected plane is based on visual inspection rather than an automated focus metric.

### Running at Another Depth

For example, to reconstruct at −7 µm without regenerating the complete Z-scan:

```bash
python run_pipeline.py \
  --specimen data/000000/001.png \
  --background data/bg/001.png \
  --z -7 \
  --skip-z-scan \
  --output results/refocused
```

## 7. Brightfield and Phase Contrast

### Brightfield

At the selected focal plane, the brightfield intensity is computed as

$$
I_{\mathrm{BF}}(x,y)=|U(x,y)|^2.
$$

### Separation of Scattered and Unscattered Fields

The normalized complex field is separated into a constant reference component (Unscattered Field) and a spatially varying component (Scattered Field).

The unscattered reference field is approximated using the spatial complex mean:

$$
U_0=\operatorname{mean}(U).
$$

The remaining field is

$$
U_{\mathrm{sc}}=U-U_0.
$$

An ideal phase plate shifts the reference component by $\pi/2$ while leaving the remaining field unchanged:

$$
U_{\mathrm{PC}}=
e^{i\pi/2}U_0+U_{\mathrm{sc}}
=iU_0+U_{\mathrm{sc}}.
$$

The resulting phase-contrast intensity is

$$
I_{\mathrm{PC}}=|U_{\mathrm{PC}}|^2.
$$

This is a simplified DC-only model of phase contrast. The spatial mean approximates the unscattered reference field rather than reproducing the complete optical phase-contrast system.

## 8. Output Files

The pipeline saves the following results inside the specified output directory:

```text
results/first/
├── phase1_fourier_sideband.png
├── phase1_reconstructed_field.png
├── phase2_z_scan_amplitude.png
├── phase2_z_scan_phase.png
├── phase3_brightfield_vs_phase_contrast.png
├── focused_field.npy
├── brightfield_intensity.npy
├── phase_contrast_intensity.npy
└── run_parameters.json
```

The Phase 2 Z-scan images are omitted when `--skip-z-scan` is specified.

PNG files provide visualizations of the reconstructed fields and imaging results.

For visualization, the display range of each image is limited to its 1st–99th percentile values to reduce the influence of extreme values. The underlying numerical data remain unchanged.

The `.npy` files preserve the numerical complex field and intensity arrays without display clipping.

The JSON file records the selected focal plane, Fourier sideband center, filter radius, pixel pitch, and background normalization diagnostics.

## 9. Reference

Y. Jo et al., "Label-free multiplexed microtomography of endogenous subcellular dynamics using generalizable deep learning," Nature Cell Biology, vol. 23, pp. 1329–1337, 2021.