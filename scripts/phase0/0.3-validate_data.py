# Step 0.3 Validate Data

from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent.parent
DATA = ROOT / "data"

SPECIMEN = DATA / "000000"
BACKGROUND = DATA / "bg"

expected = {f"{i:03d}.png" for i in range(1, 50)}

def validate_folder(folder, label):
    assert folder.is_dir(), f"Missing directory: {folder}"

    files = sorted(folder.glob("*.png"))
    names = {p.name for p in files}

    assert names == expected, (
        f"{label}: missing={expected - names}, "
        f"extra={names - expected}"
    )

    print(f"\n{label}: {len(files)} images")

    for path in files:
        with Image.open(path) as img:
            assert img.size == (976, 976), (
                f"{path.name}: wrong shape {img.size}"
            )
            assert img.mode == "L", (
                f"{path.name}: wrong mode {img.mode}"
            )
            arr = np.asarray(img)

        assert arr.dtype == np.uint8
        assert arr.min() < arr.max(), (
            f"{path.name}: constant image"
        )

    print("All images: 976 x 976, 8-bit grayscale")
    print("All images contain varying intensity values")
    return files

specimen_files = validate_folder(SPECIMEN, "Specimen")
background_files = validate_folder(BACKGROUND, "Background")

print("\nNormal illumination (001.png):")

for label, folder in [
    ("Specimen", SPECIMEN),
    ("Background", BACKGROUND),
]:
    with Image.open(folder / "001.png") as img:
        arr = np.asarray(img)

    print(
        f"{label}: shape={arr.shape}, "
        f"min={arr.min()}, max={arr.max()}, "
        f"mean={arr.mean():.2f}, std={arr.std():.2f}"
    )

print("\nTotal images:", len(specimen_files) + len(background_files))
print("Dataset validation: PASS")
