from pathlib import Path
import torch
from .build import process
from .config import SIGNS
from .model import SignGRU

model = SignGRU()
model.load_state_dict(torch.load("models/sign_gru.pt", map_location="cpu"))
model.eval()
for path in sorted(Path("data/raw").glob("*/t1_*.mp4")):
    seq = process(path)
    if seq is None:
        print(path.parent.name, "-> no raised hand detected")
        continue
    with torch.no_grad():
        p = model(torch.from_numpy(seq)[None]).softmax(1)[0]
    top = p.topk(3)
    guesses = [(SIGNS[int(i)], round(float(v), 2))
               for v, i in zip(top.values, top.indices)]
    print(f"{path.parent.name:8} right {(seq[:, 65] > 0.5).mean():.0%} "
          f"left {(seq[:, 131] > 0.5).mean():.0%} {guesses}")