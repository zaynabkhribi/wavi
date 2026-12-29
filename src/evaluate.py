import numpy as np
import torch
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, ConfusionMatrixDisplay
from .config import SIGNS, TEST_SIGNERS
from .model import SignGRU

d = np.load("data/processed/dataset.npz")
m = np.isin(d["signer"], TEST_SIGNERS)
model = SignGRU()
model.load_state_dict(torch.load("models/sign_gru.pt", map_location="cpu"))
model.eval()
with torch.no_grad():
    pred = model(torch.from_numpy(d["X"][m])).argmax(1).numpy()
labels = list(range(len(SIGNS)))
print(classification_report(d["y"][m], pred, labels=labels, target_names=SIGNS, zero_division=0))
ConfusionMatrixDisplay.from_predictions(
    d["y"][m], pred, labels=labels, display_labels=SIGNS, xticks_rotation=90)
plt.tight_layout()
plt.savefig("results/confusion.png", dpi=150)