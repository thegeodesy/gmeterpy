"""Estimation, adjustment and statistics for gravity observations."""

from gmeterpy import _resolve

_EXPORTS = {
    "AbsoluteOccupation": "occupations",
    "AdjustmentResults": "adjustment",
    "CalibrationLineFit": "calibration_line",
    "FloatingGravityFit": "vgrad",
    "Huber": "robust",
    "InstallationStudy": "installations",
    "InstrumentShift": "network",
    "JointGravityFit": "joint",
    "LevelledTraverse": "vertical",
    "LineControl": "calibration_line",
    "LoopAdjustment": "relative",
    "LoopClosures": "loop_differences",
    "LoopComparison": "loop_revision",
    "LoopRankError": "relative",
    "LoopRevision": "loop_revision",
    "LoopTies": "loop_differences",
    "MeterComparison": "meter_comparison",
    "MeterConsistency": "meter_comparison",
    "NetworkBias": "reliability",
    "NetworkComparison": "network_revision",
    "NetworkDiagnostics": "diagnostics",
    "NetworkRankError": "network",
    "NetworkReliability": "reliability",
    "NetworkRevision": "network_revision",
    "NetworkTies": "network",
    "OccupationConsistency": "consistency",
    "OccupationDifferences": "differences",
    "Occupations": "occupations",
    "REMLFit": "reml",
    "ReadingNoise": "reading_noise",
    "RelativeReadingsResults": "reading_tables",
    "RelativeDesign": "network",
    "RelativeGravityModel": "network",
    "RelativeNetworkFit": "network",
    "RelativeTieBlock": "reduced",
    "TableNetwork": "table_network",
    "VarianceDesign": "variance",
    "VerticalSurveyFit": "vertical",
    "VerticalTie": "joint",
    "arithmetic_mean": "averaging",
    "compare_meters": "meter_comparison",
    "estimate_reading_noise": "reading_noise",
    "fit_calibrated_traverse": "meter_comparison",
    "fit_calibration_line": "calibration_line",
    "fit_floating_gravity": "vgrad",
    "fit_gravity": "vgrad",
    "fit_joint_gravity": "joint",
    "fit_reading_table": "reading_tables",
    "fit_relative_loop": "relative",
    "fit_reml": "reml",
    "fit_vertical_survey": "vertical",
    "vertical_closures": "vertical",
    "validate_vertical_survey": "vertical_review",
    "review_vertical_survey": "vertical_review",
    "VerticalReview": "vertical_review",
    "installation_repeatability": "installations",
    "interpolate": "interpolation",
    "network_reliability": "reliability",
    "reml_objective": "reml",
    "rms": "descriptive",
    "scintrex_variances": "variance",
    "sigma_clip_mask": "rejection",
    "tau_outlier_test": "rejection",
    "tie_closures": "reading_tables",
    "transfer_traverse": "vertical",
    "variance_design": "variance",
    "weighted_mean": "averaging",
}
__all__ = sorted(_EXPORTS)


def __getattr__(name):
    """Resolve a public name on first use."""
    value = _resolve(__name__, _EXPORTS, name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
