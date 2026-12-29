import torch
from .config import SIGNS, END_GAP_MS, MIN_SIGN_MS, MAX_SIGN_MS, THRESHOLD
from .features import is_active, resample
from .model import SignGRU


class SignEngine:
    def __init__(self, weights="models/sign_gru.pt"):
        self.model = SignGRU()
        self.model.load_state_dict(torch.load(weights, map_location="cpu"))
        self.model.eval()
        self.buffer, self.last_active = [], 0
        self.history = []

    def push(self, t, v):
        """Reçoit une image. Renvoie un événement quand un signe se termine."""
        if is_active(v):
            self.buffer.append((t, v))
            self.last_active = t
            if t - self.buffer[0][0] >= MAX_SIGN_MS:
                return self.flush()
        elif self.buffer:
            if t - self.last_active >= END_GAP_MS:
                return self.flush()
            if v is not None:
                self.buffer.append((t, v))
        return None

    def flush(self):
        seg = [f for f in self.buffer if f[0] <= self.last_active]
        self.buffer = []
        if len(seg) < 5 or seg[-1][0] - seg[0][0] < MIN_SIGN_MS:
            return None
        with torch.no_grad():
            p = self.model(torch.from_numpy(resample(seg))[None]).softmax(1)[0]
        conf, k = float(p.max()), int(p.argmax())
        word = SIGNS[k]
        if conf < THRESHOLD:
            word = "?"
        event = {"word": word, "conf": conf, "start": seg[0][0], "end": seg[-1][0]}
        if word == "effacer":
            if self.history:
                self.history.pop()
        elif word not in ("rien", "?"):
            self.history.append(event)
        return event

    @property
    def sentence(self):
        text, spelling = "", False
        for e in self.history:
            w = e["word"]
            if w == "espace":
                spelling = False
                continue
            letter = len(w) == 1
            if text and not (letter and spelling):
                text += " "
            text += w.upper() if letter else w.replace("_", " ")
            spelling = letter
        return text

def to_srt(history):
    def ts(ms):
        s, ms = divmod(int(ms), 1000)
        m, s = divmod(s, 60)
        h, m = divmod(m, 60)
        return f"{h:02}:{m:02}:{s:02},{ms:03}"
    return "\n".join(
        f"{i}\n{ts(e['start'])} --> {ts(e['end'] + 800)}\n{e['word']}\n"
        for i, e in enumerate(history, 1))