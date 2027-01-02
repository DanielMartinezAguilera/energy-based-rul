"""Core of the prognostics model: it knows units, cycles, conditions and sensors, nothing else.

Where the data come from is the job of ``rul_adapters`` and serving predictions is the job of
``rul_service``. The core imports neither, and a test checks it. The mathematics of the thesis
(``energy_rul``) is used as a library and is never modified.

Table format, the only contract between the three layers (one row per unit and cycle):

  unit | cycle | <conditions> | <sensors> | rul (only for training and evaluation)

The names of the conditions and sensors are data, given by a ``SystemSpec``.
"""
