import numpy as np
import pytest

from generativeaikit.pretraining import utils


def test_shakespeare_vocab_is_shared() -> None:
    tok, train = utils.shakespeare_ids("train")
    assert tok.vocab_size == 84 and train.max() < 84


def test_windows() -> None:
    w = utils.windows(np.arange(10), 4, 3, np.random.default_rng(0))
    assert w.shape == (3, 4) and np.all(np.diff(w, axis=1) == 1)
    with pytest.raises(ValueError, match="fewer"):
        utils.windows(np.arange(3), 4, 1, np.random.default_rng(0))


def test_domain_texts() -> None:
    texts = utils.domain_texts(5, seed=1)
    assert tuple(texts) == utils.DOMAINS
    assert len(texts["shakespeare"]) == 200
    for name in ("dyck", "arithmetic", "copy"):
        assert texts[name].count("\n") == 5
    assert set(texts["dyck"]) <= set("()[]\n")
