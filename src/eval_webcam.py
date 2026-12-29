from pathlib import Path
import torch
from .build import process
from .config import SIGNS
from .model import SignGRU

model = SignGRU()
model.load_state_dict(torch.load("models/sign_gru.pt", map_location="cpu"))
model.eval()

total = top1 = top3 = 0
for path in sorted(Path("data/raw").glob("*/w1_*.mp4")):
    word = path.parent.name
    total += 1
    seq = process(path)
    if seq is None:
        print(word, "-> main non détectée")
        continue
    with torch.no_grad():
        p = model(torch.from_numpy(seq)[None]).softmax(1)[0]
    guesses = [SIGNS[int(i)] for i in p.topk(3).indices]
    top1 += guesses[0] == word
    top3 += word in guesses
    print(word, "->", guesses)

if total:
    print(f"Premier choix : {top1}/{total}   Dans les 3 premiers : {top3}/{total}")