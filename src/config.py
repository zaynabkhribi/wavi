from pathlib import Path
import numpy as np
import json

SIGNS = json.loads(Path("models/signs.json").read_text())

_d = Path("data/processed/dataset.npz")
_ids = sorted(set(np.load(_d)["signer"].tolist())) if _d.exists() else []
TRAIN_SIGNERS, VAL_SIGNERS, TEST_SIGNERS = _ids[:-6], _ids[-6:-3], _ids[-3:]

SEQ_LEN = 30
N_FEATURES = 136
ACTIVE_Y = 1.2
END_GAP_MS = 350
MIN_SIGN_MS = 300
MAX_SIGN_MS = 4000
THRESHOLD = 0.50