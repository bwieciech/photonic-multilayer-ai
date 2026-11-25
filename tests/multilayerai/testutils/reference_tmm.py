"""Independent scalar reference for spectra on the test wavelength grid."""

import numpy as np
from tmm import coh_tmm


def reference_rta(materials, thicknesses_um, wavelengths_um, indices_by_alias):
    spectrum = []
    for wavelength in wavelengths_um:
        indices = [complex(indices_by_alias[name](wavelength)) for name in materials]
        result = coh_tmm("s", indices, thicknesses_um, 0.0, wavelength)
        r, t = result["R"], result["T"]
        spectrum.append((r, t, 1 - r - t))
    return np.asarray(spectrum)
