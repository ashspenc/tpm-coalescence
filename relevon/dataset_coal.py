import numpy as np
from relevon import Dataset

# A Dataset wraps observed values with provenance metadata.
# values should be a list of observations aligned with the records in your
# statistical configuration.
#
# Synthetic data: Poisson counts (seed 0) drawn from model.py at the values in
# parameters.py. Each entry is 2*sqrt(counts) for one record in
# statistical_configuration.py (instrument bins ~1 um wide from 1 to 20 um),
# matching predict_record in model.py.
# Raw counts per bin:
#   record 0: [237, 311, 440, 435, 409, 340, 230, 134, 54, 25, 11, 4, 0, 0, 0, 0, 0, 0, 0]
dataset = Dataset(
    values=[
        2.0 * np.sqrt(np.array([237, 311, 440, 435, 409, 340, 230, 134, 54, 25, 11, 4, 0, 0, 0, 0, 0, 0, 0], dtype=float)),   # record 0
    ],
    statistical_configuration="statistical_configuration",
    metadata={
        "description": "Synthetic chamber DSD with coalescence: Poisson counts from the FP-Smol steady model with the Hall kernel at the values in parameters.py "
                       "(seed 0), stored as 2*sqrt(counts)",
        "source": "synthetic, from model.py",
    },
)
