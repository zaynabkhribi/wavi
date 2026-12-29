import numpy as np
import torch
from torch import nn
from sklearn.metrics import f1_score
from .config import TRAIN_SIGNERS, VAL_SIGNERS
from .model import SignGRU, augment


def main():
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    d = np.load("data/processed/dataset.npz")
    X, y, who = d["X"], d["y"], d["signer"]
    tr = np.where(np.isin(who, TRAIN_SIGNERS))[0]
    va = np.where(np.isin(who, VAL_SIGNERS))[0]
    print("Train:", len(tr), "Validation:", len(va), flush=True)
    if len(tr) == 0 or len(va) == 0:
        raise SystemExit("Empty set: check the recordings and config.py")

    model = SignGRU()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)
    best, wait = -1.0, 0

    for epoch in range(150):
        model.train()
        rng.shuffle(tr)
        for i in range(0, len(tr), 32):
            idx = tr[i:i + 32]
            xb = torch.from_numpy(np.stack([augment(X[j], rng) for j in idx]))
            loss = loss_fn(model(xb), torch.from_numpy(y[idx]).long())
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            pred = model(torch.from_numpy(X[va])).argmax(1).numpy()
        f1 = f1_score(y[va], pred, average="macro")
        print(epoch, round(loss.item(), 3), round(float(f1), 3), flush=True)
        if f1 > best:
            best, wait = f1, 0
            torch.save(model.state_dict(), "models/sign_gru.pt")
        else:
            wait += 1
            if wait >= 25:
                break
    print("Best validation F1:", best)


if __name__ == "__main__":
    main()