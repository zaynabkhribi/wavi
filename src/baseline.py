import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from .config import TRAIN_SIGNERS, VAL_SIGNERS

d = np.load("data/processed/dataset.npz")
X, y, who = d["X"], d["y"], d["signer"]
# moyenne, écart type, début, milieu et fin de chaque caractéristique
F = np.concatenate([X.mean(1), X.std(1), X[:, 0], X[:, 15], X[:, -1]], axis=1)
tr, va = np.isin(who, TRAIN_SIGNERS), np.isin(who, VAL_SIGNERS)
clf = RandomForestClassifier(n_estimators=300, random_state=42).fit(F[tr], y[tr])
print("F1 macro validation :", f1_score(y[va], clf.predict(F[va]), average="macro"))