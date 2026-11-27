# Make a comparison csv between z = 0 and z = 5

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def field_statistics(field):
    amplitude = np.abs(field)
    phase = np.angle(field)

    return [
        np.median(amplitude),
        np.percentile(amplitude, 1),
        np.percentile(amplitude, 99),
        np.percentile(phase, 1),
        np.percentile(phase, 99),
    ]


def main():
    field_z0 = np.load(
        ROOT / "outputs/phase1/normalized_field.npy"
    )
    field_z5 = np.load(
        ROOT / "outputs/phase2/normalized_z_plus5um.npy"
    )

    stats_z0 = field_statistics(field_z0)
    stats_z5 = field_statistics(field_z5)

    metrics = [
        "Amplitude Median",
        "Amplitude P1",
        "Amplitude P99",
        "Phase P1",
        "Phase P99",
    ]

    rows = [
        [name, f"{v0:.6f}", f"{v5:.6f}"]
        for name, v0, v5 in zip(metrics, stats_z0, stats_z5)
    ]

    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.axis("off")

    ax.set_title(
        "Comparison with z = 0",
        fontsize=18,
        fontweight="bold",
        loc="left",
        pad=20,
    )

    table = ax.table(
        cellText=rows,
        colLabels=["Metric", "z = 0 um", "z = +5 um"],
        cellLoc="center",
        colLoc="center",
        colWidths=[0.5, 0.25, 0.25],
        bbox=[0, 0.05, 1, 0.85],
    )

    table.auto_set_font_size(False)
    table.set_fontsize(12)

    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("#DDDDDD")
        cell.set_linewidth(0.5)

        if row == 0:
            cell.set_facecolor("#EAEFF5")
            cell.set_text_props(weight="bold")
        else:
            cell.set_facecolor(
                "#FFFFFF" if row % 2 else "#F7F9FC"
            )

        if col == 0:
            cell.get_text().set_ha("left")

    output = RESULTS_DIR / "z0_vs_zplus5_comparison.png"
    fig.savefig(output, dpi=250, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
