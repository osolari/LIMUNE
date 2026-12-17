import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))


@pytest.fixture
def blobs():
    rng = np.random.default_rng(0)
    centres = rng.normal(0, 6, size=(5, 10))
    X = np.concatenate([c + rng.normal(size=(120, 10)) for c in centres]).astype(np.float32)
    y = np.repeat(np.arange(5), 120)
    return X, y


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)
    np.random.seed(0)
