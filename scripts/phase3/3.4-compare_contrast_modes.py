# Step 3.4 Brightfield vs. Phase Contrast Comparison
# We won't be doing any more calculation this time.
# This script will create comparison figure to show the result. 

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]

INPUT_DIR = ROOT / "outputs" / "phase3"
RESULTS_DIR = ROOT / "results" / "phase3"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

def main():
    brightfield = np.load(INPUT_DIR / "brightfield_intensity.npy")
    phase_contrast = np.load(INPUT_DIR / "phase_contrast_intensity.npy")

    # Central cell region
    ys = slice(240, 660)
    xs = slice(280, 720)

    bf_crop = brightfield[ys, xs]
    pc_crop = phase_contrast[ys, xs]

    # Enhanced display ranges
    bf_limits = np.percentile(brightfield, [1, 99])
    pc_limits = np.percentile(phase_contrast, [1, 99])

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    panels = [
        (brightfield, "Brightfield - Full Image", bf_limits),
        (phase_contrast, "Phase Contrast - Full Image", pc_limits),
        (bf_crop, "Brightfield - Central ROI", np.percentile(bf_crop, [1, 99])),
        (pc_crop, "Phase Contrast - Central ROI", np.percentile(pc_crop, [1, 99])),
    ]

    for ax, (image, title, limits) in zip(axes.flat, panels):
        im = ax.imshow(
            image,
            cmap="Blues",
            vmin=limits[0],
            vmax=limits[1],
        )
        ax.set_title(title)
        ax.set_xlabel("x (pixels)")
        ax.set_ylabel("y (pixels)")
        fig.colorbar(im, ax=ax, shrink=0.8)

    fig.suptitle("Brightfield vs. Ideal Phase Contrast", fontsize=16)
    fig.tight_layout()

    output = RESULTS_DIR / "brightfield_vs_phase_contrast.png"
    fig.savefig(output, dpi=220)
    plt.close(fig)

    print("Comparison of Imaging Modes")
    print("-" * 50)
    print(f"Brightfield P1-P99: {bf_limits}")
    print(f"Phase Contrast P1-P99: {pc_limits}")
    print(f"ROI: x=280:720, y=240:660")
    print(f"Saved: {output}")
    print("\nStep 3.4: PASS")

if __name__ == "__main__":
    main()
