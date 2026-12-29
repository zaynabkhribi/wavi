import numpy as np
from .config import ACTIVE_Y, SEQ_LEN, N_FEATURES


def frame_features(hands, pose, w, h):
    if not pose.pose_landmarks:
        return None
    p = pose.pose_landmarks[0]
    xy = lambda i: np.array([p[i].x * w, p[i].y * h])
    center = (xy(11) + xy(12)) / 2
    scale = np.linalg.norm(xy(11) - xy(12)) + 1e-6

    v = np.zeros(N_FEATURES, dtype=np.float32)
    v[132:134] = (xy(13) - center) / scale
    v[134:136] = (xy(14) - center) / scale

    used = set()
    for lms in hands.hand_landmarks:
        pts = np.array([[l.x * w, l.y * h, l.z * w] for l in lms])
        # slot 0 = your right hand (pose wrist 16), slot 1 = left (15)
        right = np.linalg.norm(pts[0, :2] - xy(16))
        left = np.linalg.norm(pts[0, :2] - xy(15))
        slot = 0 if right <= left else 1
        if slot in used:
            slot = 1 - slot
        used.add(slot)
        pos = (pts[0, :2] - center) / scale
        if pos[1] >= ACTIVE_Y:
            continue
        pts[:, 2] = 0
        palm = np.linalg.norm(pts[9, :2] - pts[0, :2]) + 1e-6
        o = slot * 66
        v[o:o + 63] = ((pts - pts[0]) / palm).ravel()
        v[o + 63:o + 65] = pos
        v[o + 65] = 1.0
    return v


def is_active(v):
    return v is not None and any(
        v[o + 65] > 0.5 and v[o + 64] < ACTIVE_Y for o in (0, 66))


def resample(frames):
    def height(v):
        return min([v[o + 64] for o in (0, 66) if v[o + 65] > 0.5], default=np.inf)

    ys = np.array([height(v) for _, v in frames])
    keep = np.where(ys < ys.min() + 0.6)[0]
    frames = frames[keep[0]:keep[-1] + 1]

    t = np.array([f[0] for f in frames], dtype=float)
    x = np.stack([f[1] for f in frames])
    x[:, 132:136] = 0
    target = np.linspace(t[0], t[-1], SEQ_LEN)
    return np.stack([np.interp(target, t, x[:, j])
                     for j in range(x.shape[1])], axis=1).astype(np.float32)

def mirror(seq):
    """Simule un gaucher : inverse les x et échange les deux mains."""
    s = seq.copy()
    for o in (0, 66):
        s[:, o:o + 63:3] *= -1
        s[:, o + 63] *= -1
    s[:, [132, 134]] *= -1
    order = np.r_[66:132, 0:66, 134:136, 132:134]
    return s[:, order]