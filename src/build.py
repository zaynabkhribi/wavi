from pathlib import Path
import numpy as np
from .config import SIGNS
from .features import frame_features, is_active, resample
from .landmarks import LandmarkExtractor, read_video


def process(path):
    ex = LandmarkExtractor()
    frames = []
    for t, img in read_video(path):
        h, w = img.shape[:2]
        v = frame_features(*ex(img, t), w, h)
        if v is not None:
            frames.append((t, v))
    ex.close()
    active = [i for i, (_, v) in enumerate(frames) if is_active(v)]
    if len(active) < 5:
        return None
    return resample(frames[active[0]:active[-1] + 1])


if __name__ == "__main__":
    X, y, who = [], [], []
    for label, sign in enumerate(SIGNS):
        for path in sorted(Path("data/raw", sign).glob("*.mp4")):
            seq = process(path)
            if seq is None:
                print("À vérifier :", path)
                continue
            X.append(seq)
            y.append(label)
            who.append(path.stem.split("_")[0])
    np.savez_compressed("data/processed/dataset.npz",
                        X=np.stack(X), y=np.array(y), signer=np.array(who))
    print(len(X), "séquences")