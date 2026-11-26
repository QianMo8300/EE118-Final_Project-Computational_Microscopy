# Step 1.6 Physical Validation & Interpretation
# Check the four corner and see if Amplitude around 1 and Phase constant.

from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
field = np.load(ROOT / "outputs/phase1/normalized_field.npy")

assert field.shape == (976, 976)
assert np.all(np.isfinite(field))

amplitude = np.abs(field)
phase = np.angle(field)

regions = {
    "Top-left": (slice(50, 150), slice(50, 150)),
    "Top-right": (slice(50, 150), slice(800, 900)),
    "Bottom-left": (slice(800, 900), slice(50, 150)),
    "Bottom-right": (slice(800, 900), slice(800, 900)),
}

print("Background region diagnostics")
print("-" * 65)

for name, (ys, xs) in regions.items():
    a = amplitude[ys, xs]
    p = phase[ys, xs]

    # Circular statistics for wrapped phase
    mean_phasor = np.mean(np.exp(1j * p))
    phase_mean = np.angle(mean_phasor)
    phase_spread = np.sqrt(
        -2 * np.log(max(np.abs(mean_phasor), 1e-15))
    )

    print(
        f"{name:14s} | "
        f"A mean={a.mean():.4f} "
        f"A std={a.std():.4f} | "
        f"Phase mean={phase_mean:.4f} "
        f"Phase spread={phase_spread:.4f} rad"
    )

print("\nField is finite: PASS")
