"""Concrete crack detection and sub-pixel width measurement in millimetres.

Pipeline: scale calibration (printed marker or given mm/px), illumination flattening, multi-scale
Frangi ridge filter, hysteresis segmentation, skeletonisation with spur pruning, and width along the
skeleton (distance transform and sub-pixel profile fit). See ``crackmeter.pipeline.measure``.
"""

__version__ = "0.1.0"
