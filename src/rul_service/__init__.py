"""Production serving layer for the thesis model (energy_rul).

The research code in ``energy_rul`` is used as a library and is never modified: this package
only freezes a trained model into versioned artifacts and serves predictions for one engine
at a time.
"""

__version__ = "0.1.0"
