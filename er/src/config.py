"""Central settings. Paths can be overridden with environment variables."""
import os
from pathlib import Path

DATA = Path(os.environ.get("ER_DATA", "dataset"))    # folder that contains train/ and test/
WORK = Path(os.environ.get("ER_WORK", "work"))       # every intermediate file lives here
OUT = Path(os.environ.get("ER_OUT", "output"))       # final TSVs
MODEL_DIR = WORK / os.environ.get("ER_MODEL_DIR", "model")   # model + decision rule (model2 = decoy-aware retrain)
SEED = 42
N_JOBS = int(os.environ.get("ER_JOBS", os.cpu_count() or 2))

# ---- training sample (cluster sampling) -------------------------------------------------
# A share of train S1 entities per country, with ALL their true matches, plus the same share
# of the unmatched (distractor) S2/S3 records. Keeps singleton rate, cluster sizes and the
# distractor ratio realistic while cutting compute by ~1/TRAIN_FRAC.
TRAIN_FRAC = float(os.environ.get("ER_TRAIN_FRAC", 0.15))
N_FOLDS = 5
LOCKBOX_FRAC = 0.15          # share of sampled S1 held out for honest go/no-go checks
# synthetic decoys per sampled S1 added to the train pool (see decoys.py). Off: measured on the real data, train
# already holds ~160k house-number decoys (about half the test rate), and a one-word name change at the S1's
# address is 96-99.6% a TRUE match in train, so synthetic name decoys would teach the opposite of the data.
DECOY_RATE = float(os.environ.get("ER_DECOY_RATE", 0.0))

# ---- normalization / mining --------------------------------------------------------------
MIN_SWAP = int(os.environ.get("ER_MIN_SWAP", 60))   # min count for a mined token mapping (30 merged creative/frontier->center)

# ---- blocking (CPU) ----------------------------------------------------------------------
MAX_DF = int(os.environ.get("ER_MAX_DF", 400))      # ignore keys shared by more records
KEYS_PER_RECORD = 14         # rarest keys kept per record
TOPK_FWD = int(os.environ.get("ER_TOPK_FWD", 8))    # candidates per S1 per source (S2, S3)
TOPK_REV = 3                 # S1 candidates per S2/S3 record
BLOCK_CHUNK = 20000          # S1 rows per join chunk (lower it if RAM is tight)
FEAT_CHUNK = int(os.environ.get("ER_FEAT_CHUNK", 1_000_000))  # pairs per feature slice (RAM only, same values)

# ---- embeddings (GPU, optional) ----------------------------------------------------------
EMB_MODEL = os.environ.get("ER_EMB_MODEL", "intfloat/multilingual-e5-small")
EMB_BATCH = int(os.environ.get("ER_EMB_BATCH", 512))
EMB_DEVICE = os.environ.get("ER_EMB_DEVICE", "auto")          # auto = cuda > mps (Apple GPU) > cpu
EMB_SCORE_GB = float(os.environ.get("ER_EMB_SCORE_GB", 1.5))  # size of one query x pool score block
EMB_TOPK_FWD = int(os.environ.get("ER_EMB_TOPK_FWD", 4))   # extra candidates per S1 per source from embeddings
EMB_TOPK_REV = 2

# ---- model ---------------------------------------------------------------------------------
LGB_PARAMS = dict(
    objective="binary", learning_rate=0.05, num_leaves=127, min_data_in_leaf=100,
    feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
    verbose=-1, seed=SEED,
)
LGB_ROUNDS = 3000
LGB_EARLY_STOP = 100
