"""Shared tuning defaults; no ROS imports, usable by offline tests."""
from dataclasses import asdict
from .EKF import EKF_DEFAULTS
from .feature_extraction import FParams

# Preserve the existing generic_min_points YAML name for compatibility.
FEATURE_KEYS = {k: ('generic_min_points' if k == 'min_points' else k) for k in asdict(FParams())}
# Derive public defaults from the extractor, avoiding duplicate hardcoded values.
FEATURE_DEFAULTS = {FEATURE_KEYS[k]: v for k, v in asdict(FParams()).items()}

# Translate public names back to FParams constructor arguments.
def feature_kwargs(values):
    return {k: values[v] for k, v in FEATURE_KEYS.items() if v in values}

# Select only recognized EKF settings; unrelated ROS keys are not forwarded.
def ekf_kwargs(values):
    return {k: values[k] for k in EKF_DEFAULTS if k in values}
