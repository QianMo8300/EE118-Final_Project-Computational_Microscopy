from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
OUTPUTS_DIR = ROOT / "outputs" / "phase1"
RESULTS_DIR = ROOT / "results" / "phase1"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def main():
    field = np.load(OUTPUTS_DIR / "normalized_field.npy")
    background = np.load(OUTPUTS_DIR / "background_field_raw.npy")

    amplitude = np.abs(field)
    phase = np.angle(field)

    # Numerical statistics
    percentiles = [0, 1, 25, 50, 75, 99, 100]

    print("Amplitude percentiles:")
    print(np.percentile(amplitude, percentiles))

    print("\nPhase percentiles (rad):")
    print(np.percentile(phase, percentiles))

    threshold = 1e-3 * np.median(np.abs(background))
    protected = np.count_nonzero(np.abs(background) < threshold)

    print(f"\nProtected background pixels: {protected}/{background.size}")

    # Full and enhanced display ranges
    amp_full = (amplitude.min(), amplitude.max())
    amp_enhanced = np.percentile(amplitude, [1, 99])

    phase_full = (-np.pi, np.pi)
    phase_enhanced = np.percentile(phase, [1, 99])

    # 2x2 comparison
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    images = [
        (axes[0, 0], amplitude, "Amplitude - Full Range", "gray", amp_full),
        (axes[0, 1], amplitude, "Amplitude - Enhanced", "gray", amp_enhanced),
        (axes[1, 0], phase, "Phase - Full Range", "twilight", phase_full),
        (axes[1, 1], phase, "Phase - Enhanced", "twilight", phase_enhanced),
    ]

    for ax, image, title, cmap, limits in images:
        im = ax.imshow(
            image,
            cmap=cmap,
            vmin=limits[0],
            vmax=limits[1],
        )

        ax.set_title(title)
        ax.set_xlabel("x (pixels)")
        ax.set_ylabel("y (pixels)")
        fig.colorbar(im, ax=ax, shrink=0.8)

    fig.tight_layout()

    output = RESULTS_DIR / "field_visualization.png"
    fig.savefig(output, dpi=200)
    plt.close(fig)

    print(f"\nSaved: {output}")
    print("Step 1.5: PASS")


if __name__ == "__main__":
    main()
