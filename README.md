
# EE118 Final Project: Computational Microscopy

**UC Berkeley | EE118/218A | Fall 2026**

## 1. Project Overview

This project reconstructs complex optical fields from experimentally
acquired off-axis holograms and simulates different microscopy
imaging modes.

The reconstruction pipeline includes:

1. Part 1: Complex field retrieval using Fourier sideband filtering.
2. Part 1: Background normalization of the reconstructed field.
3. Part 2: Numerical refocusing using the angular spectrum method.
4. Part 3: Brightfield image formation.
5. Part 3: Ideal phase-contrast image simulation.

The implementation covers Parts 1–3 of the EE118/218A Term Project.
Synthetic aperture reconstruction (Part 4) is not included.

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

All commands in this README should be executed from the
project root directory.

## 3. Input Data

The pipeline accepts a matched pair of specimen and
background holograms.

Each hologram should be a two-dimensional grayscale PNG
image acquired under the same illumination condition.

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
| Detection numerical aperture | 1.20 |
| Effective magnification (M) | 58.33 |
| Camera pixel pitch (p) | 4.8 µm |

The object-plane pixel pitch is calculated as

$$
\Delta x = \Delta y = \frac{p}{M}
$$

which gives approximately 0.08229 µm per pixel.

These parameters correspond to the original dataset.
They must be updated when using data acquired with
different microscope settings.

## 4. Running the Pipeline

The complete reconstruction can be executed using:

```bash
python run_pipeline.py \
  --specimen data/000000/001.png \
  --background data/bg/001.png \
  --z -10 \
  --output results/final
```

### Command-Line Arguments

| Argument | Description |
|---|---|
| `--specimen` | Path to the specimen hologram |
| `--background` | Path to the matching background hologram |
| `--z` | Selected propagation depth in µm |
| `--output` | Directory for generated results |
| `--radius` | Fourier sideband filter radius in pixels |
| `--sideband-x` | Manually specified sideband x-coordinate |
| `--sideband-y` | Manually specified sideband y-coordinate |
| `--skip-z-scan` | Skip the depth-scan visualization |

The pipeline performs Fourier field retrieval,
numerical propagation, background normalization,
brightfield imaging, and ideal phase-contrast simulation.

## 5. Fourier Sideband Selection

The original holograms contain two conjugate Fourier
sidebands resulting from off-axis interference.

The upper-left sideband is used consistently for
both specimen and background reconstruction.

### Automatic Detection

By default, the pipeline detects a carrier peak
within a predefined upper-left search region.

The selected Fourier region is displayed in:

```text
phase1_fourier_sideband.png
```


## 6. Numerical Refocusing

Numerical refocusing is implemented using the
angular spectrum method:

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

The implementation uses the positive propagation phase convention
$e^{+ik_z z}$ specified in the project instructions.

The specimen and background fields are propagated
separately to the same depth before normalization:

$$
U_{\mathrm{norm}}(x,y,z)=
\frac{U_s(x,y,z)}{U_b(x,y,z)}.
$$

### Selecting the Focal Plane

By default, the pipeline generates amplitude and
phase Z-scan images from −10 to +10 µm in
1 µm increments.

For the original dataset, the selected plane is

$$
z^*=-10\,\mu\mathrm{m}.
$$

At this depth, the central cell cluster shows
more distinguishable circular boundaries and
internal granular structures than at z = 0.


### Running at Another Depth

For example, to reconstruct at −7 µm without
regenerating the complete Z-scan:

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

At the selected focal plane, the brightfield
intensity is computed as

$$
I_{\mathrm{BF}}(x,y)=|U(x,y)|^2.
$$

### Seperation of Scattered and Unscattered fields. 

The normalized complex field is separated into
a constant reference component (Unscattered Field) and a spatially
varying component (Scattered Field).

The unscattered reference field is approximated
using the spatial complex mean:

$$
U_0=\operatorname{mean}(U).
$$

The remaining field is

$$
U_{\mathrm{sc}}=U-U_0.
$$

An ideal phase plate shifts the reference component
by $\pi/2$ while leaving the remaining field unchanged:

$$
U_{\mathrm{PC}}=
e^{i\pi/2}U_0+U_{\mathrm{sc}}
=iU_0+U_{\mathrm{sc}}.
$$

The resulting phase-contrast intensity is

$$
I_{\mathrm{PC}}=|U_{\mathrm{PC}}|^2.
$$


## 8. Output Files

The pipeline saves the following results
inside the specified output directory:

```text
results/final/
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

The Phase 2 Z-scan images are omitted when
`--skip-z-scan` is specified.

PNG files provide visualizations of the reconstructed
fields and imaging results.

The `.npy` files preserve the numerical complex
field and intensity arrays without display clipping.

The JSON file records the selected focal plane,
Fourier sideband center, filter radius, pixel pitch,
and background normalization diagnostics.

## 9. Reference

Y. Jo et al., "Label-free multiplexed microtomography
of endogenous subcellular dynamics using generalizable
deep learning," Nature Cell Biology, vol. 23,
pp. 1329–1337, 2021.
