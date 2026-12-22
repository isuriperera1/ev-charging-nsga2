"""All settings in one place. Every number here must be justified in the report."""
import os
from pathlib import Path

_default_root = "/kaggle/working" if os.path.isdir("/kaggle/working") else str(Path(__file__).resolve().parent)
ROOT = Path(os.environ.get("CW_ROOT", _default_root))      # outputs go to ROOT/results; data to ROOT/UrbanEV/data (or set CW_DATA)
DATA_DIR = Path(os.environ.get("CW_DATA", ROOT / "UrbanEV" / "data"))
OUT_DIR = ROOT / "results"

# --- splits -------------------------------------------------------------------
TRAIN_END = "2022-12-01"   # train: 1 Sep - 30 Nov 2022
CAL_END = "2023-01-01"     # calibration (residuals): Dec 2022; held-out: Jan-Feb 2023

# --- calendar (ML features) ---------------------------------------------------------
HOLIDAYS = [                                  # (first day, last day), inclusive
    ("2022-09-10", "2022-09-12"),             # Mid-Autumn [verified: State Council 2022 notice]
    ("2022-10-01", "2022-10-07"),             # National Day [verified]
    ("2022-12-31", "2023-01-02"),             # New Year [verified: State Council notice of 8 Dec 2022]
    ("2023-01-21", "2023-01-27"),             # Spring Festival [verified: same notice]
]
MAKEUP_WORKDAYS = ["2022-10-08", "2022-10-09",  # [verified]
                   "2023-01-28", "2023-01-29"]  # [verified: same notice]

# --- censoring ------------------------------------------------------------------------
CENSOR_DELTA = 0           # cell censored if load >= piles - delta (sensitivity: 1 for zones >= 20 piles)

# --- cleaning (stuck readings) --------------------------------------------------------
CLEAN_FULL_RUN_H = 24         # mask cells inside a run of >= this many hours exactly at capacity (None = off)
CLEAN_IDENTICAL_RUN_H = None  # also mask runs of >= this many hours at ONE identical value (sensitivity: 48)

# --- simulator (sensitivity-test these) -------------------------------------------
SPILL_RADIUS_M = 5000.0    # drivers consider zones within 5 km
SPILL_SHARE = 0.8          # sigma: share of overflow willing to go elsewhere
SPILL_ROUNDS = 3

# --- problem --------------------------------------------------------------------------
BUDGET_SHARE = 0.10        # up to +10% ports
CAP_MULT = 1.0             # a zone may add at most CAP_MULT x its current piles (i.e. at most double)
FIXED_COST = 15.0          # F, port-equivalents per expanded zone (needs a source or sensitivity)
CVAR_ALPHA = 0.10
GROWTH_CASES = {1.1: 0.25, 1.3: 0.5, 1.75: 0.25}   # demand multiplier -> probability. The multipliers 1.1 / 1.3 / 1.75 come from Shenzhen NEV growth figures (charging volume, fleet size, 2025 target); the 25/50/25 weights are an assumption, varied in E8

# --- scenarios / NSGA-II -------------------------------------------------------------
S_OPT, S_FINAL = 100, 500
POP_SIZE, N_GEN = 100, 200
SEED = 0

# --- ML (censored demand) --------------------------------------------------------------
ML_SHIFT = 0.1             # AFT needs labels > 0: model u + shift, u = occupied piles / piles (sensitivity: 0.05, 0.2)
ML_ROUNDS = 600            # upper limit; training stops early on the calibration month
ML_EARLY_STOP = 30
ML_SCALES = (0.2, 0.3, 0.4, 0.6)   # AFT spread (sigma on the log scale): the value with the best calibration likelihood is used
ML_PARAMS = dict(max_depth=4, eta=0.08, subsample=0.8, colsample_bytree=0.8, min_child_weight=100, reg_lambda=10)
