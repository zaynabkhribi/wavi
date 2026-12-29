import io, zipfile
from types import SimpleNamespace as NS
import numpy as np
import pandas as pd
from .config import SIGNS
from .features import frame_features, is_active, resample

W, H = 0.75, 1.0   # assumed portrait video


def points(part):
    return [NS(x=r.x, y=r.y, z=r.z) for r in part.sort_values("landmark_index").itertuples()]


def convert(df):
    frames = []
    for n, (_, f) in enumerate(df.groupby("frame")):
        pose = points(f[f.type == "pose"])
        if len(pose) < 33 or np.isnan(pose[11].x):
            continue
        hands, sides = [], []
        for kind, side in (("right_hand", "Left"), ("left_hand", "Right")):
            part = f[f.type == kind]
            if len(part) == 21 and not part.x.isna().any():
                hands.append(points(part))
                sides.append([NS(category_name=side)])
        v = frame_features(NS(hand_landmarks=hands, handedness=sides),
                           NS(pose_landmarks=[pose]), W, H)
        frames.append((n * 33, np.nan_to_num(v)))
    active = [i for i, (_, v) in enumerate(frames) if is_active(v)]
    if len(active) < 5:
        return None
    return resample(frames[active[0]:active[-1] + 1])


z = zipfile.ZipFile("data/subset.zip")
meta = pd.read_csv(z.open("train.csv"))
meta = meta[meta.sign.isin(SIGNS)]
X, y, who = [], [], []
for i, r in enumerate(meta.itertuples(), 1):
    seq = convert(pd.read_parquet(io.BytesIO(z.read(r.path))))
    if seq is not None:
        X.append(seq)
        y.append(SIGNS.index(r.sign))
        who.append(f"k{r.participant_id}")
    if i % 100 == 0:
        print(i, "/", len(meta), flush=True)
np.savez_compressed("data/processed/dataset.npz",
                    X=np.stack(X), y=np.array(y), signer=np.array(who))
print(len(X), "sequences")