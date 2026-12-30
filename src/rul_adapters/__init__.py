"""Adapters: each one turns a data source into the table format of ``rul_core``.

A new source needs a ``SystemSpec`` (names of its conditions and sensors) and a function that
returns a table with the columns unit, cycle, conditions, sensors and rul.
"""
