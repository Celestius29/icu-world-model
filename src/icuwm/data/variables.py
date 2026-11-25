"""Canonical variable lists for PhysioNet 2012 (order defines tensor channels)."""

STATIC_PARAMS = ["Age", "Gender", "Height", "ICUType", "Weight"]

# 37 time-varying variables (alphabetical, case-sensitive sort as in the challenge docs).
TIME_VARYING = [
    "ALP", "ALT", "AST", "Albumin", "BUN", "Bilirubin", "Cholesterol", "Creatinine",
    "DiasABP", "FiO2", "GCS", "Glucose", "HCO3", "HCT", "HR", "K", "Lactate", "MAP",
    "MechVent", "Mg", "NIDiasABP", "NIMAP", "NISysABP", "Na", "PaCO2", "PaO2",
    "Platelets", "RespRate", "SaO2", "SysABP", "Temp", "TroponinI", "TroponinT",
    "Urine", "WBC", "Weight", "pH",
]
assert len(TIME_VARYING) == 37
VAR_INDEX = {v: i for i, v in enumerate(TIME_VARYING)}

# Variables excluded from forecast targets / losses / metrics (MechVent is constant 1;
# its information is in the mask, so it is an input / future action channel only).
NON_TARGET = ["MechVent"]
TARGET_VARS = [v for v in TIME_VARYING if v not in NON_TARGET]
TARGET_INDEX = [VAR_INDEX[v] for v in TARGET_VARS]
assert len(TARGET_VARS) == 36
