import numpy as np
from src.features import mirror, resample


def test_mirror_twice_is_identity():
    x = np.random.rand(30, 136).astype(np.float32)
    assert np.allclose(mirror(mirror(x)), x)


def test_resample_shape():
    frames = [(i * 33, np.ones(136)) for i in range(10)]
    assert resample(frames).shape == (30, 136)