# Step 3.2 Seperate Unscattered / Scattered

import numpy as np


def separate_fields(field):
    """
    Separate a complex field into a constant DC reference
    and a zero-mean spatially varying component.
    """
    if field.ndim != 2:
        raise ValueError("Field must be a 2D array")

    unscattered = np.mean(field)
    scattered = field - unscattered

    return unscattered, scattered
