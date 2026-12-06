import numpy as np
import pytest

from generativeaikit import neural as nn
from generativeaikit.multimodal import (
    ShowAndTell,
    ShowAttendTell,
    image_text,
    soft_attention,
    train_captioner,
)


@pytest.fixture(scope="module")
def data():
    return image_text(64, seed=0)


def test_soft_attention_weights_and_gradients():
    rng = np.random.default_rng(0)
    a = nn.Tensor(rng.normal(size=(2, 5, 3)), requires_grad=True)
    h = nn.Tensor(rng.normal(size=(2, 4)), requires_grad=True)
    Wa = nn.Tensor(rng.normal(size=(3, 6)), requires_grad=True)
    Wh = nn.Tensor(rng.normal(size=(4, 6)), requires_grad=True)
    w = nn.Tensor(rng.normal(size=6), requires_grad=True)
    z, alpha = soft_attention(a, h, Wa, Wh, w)
    assert np.allclose(alpha.data.sum(axis=1), 1.0)
    assert np.allclose(z.data, np.einsum("bn,bnd->bd", alpha.data, a.data))
    r = nn.gradcheck(lambda *t: nn.sum(soft_attention(*t)[0] ** 2), [a, h, Wa, Wh, w])
    assert r.passed


def test_equal_regions_get_equal_weight():
    a = nn.Tensor(np.ones((1, 4, 2)))
    _, alpha = soft_attention(
        a,
        nn.Tensor(np.ones((1, 3))),
        nn.Tensor(np.ones((2, 2))),
        nn.Tensor(np.ones((3, 2))),
        nn.Tensor(np.ones(2)),
    )
    assert np.allclose(alpha.data, 0.25)


@pytest.mark.parametrize("cls", [ShowAndTell, ShowAttendTell])
def test_captioners_learn(data, cls):
    m = cls(embed=8, hidden=16)
    assert m.num_parameters() < 25_000
    r = train_captioner(m, data, steps=40, batch=16)
    assert r.losses[-5:].mean() < 0.5 * r.losses[:5].mean()
    caps = m.caption(data.images[:3])
    assert len(caps) == 3 and all(c.split()[0] == "a" for c in caps)


def test_alphas_cover_every_word(data):
    m = ShowAttendTell(embed=8, hidden=16)
    m(data.images[:2], data.tokens[:2, :-1])
    assert m.alphas.shape == (2, 9, 16)
    assert np.allclose(m.alphas.sum(axis=-1), 1.0)
