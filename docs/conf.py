"""Sphinx configuration for the gMeterPy landing page."""

project = "gMeterPy"
copyright = "2019-2026, Ilya Oshchepkov"
author = "Ilya Oshchepkov"

extensions = ["sphinx.ext.doctest"]
exclude_patterns = ["_build"]
html_theme = "furo"
html_title = "gMeterPy documentation"
html_use_index = False
