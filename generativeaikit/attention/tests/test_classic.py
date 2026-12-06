import numpy as np
import pytest

from generativeaikit import neural as nn
from generativeaikit.attention import AdditiveAttention, MultiplicativeAttention, Seq2SeqAttention
from generativeaikit.attention.systems.classic import SEQ2SEQ_SCORES


def _softmax(z: np.ndarray) -> np.ndarray:
    e = np.exp(z - z.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def test_additive_scores_match_the_closed_form_and_masks_block_keys() -> None:
    g = np.random.default_rng(0)
    q, k = g.normal(size=(2, 3)), g.normal(size=(2, 5, 4))
    att = AdditiveAttention(3, 4, 6, rng=0)
    h = np.tanh(k @ att.w_k.weight.data + (q @ att.w_q.weight.data)[:, None])
    w = _softmax((h @ att.v.weight.data)[..., 0])
    c, a = att(nn.Tensor(q), nn.Tensor(k))
    assert np.allclose(a.data, w) and np.allclose(c.data, np.einsum("bs,bsd->bd", w, k))
    mask = np.zeros((2, 5), bool)
    mask[:, 3:] = True
    _, a = att(nn.Tensor(q), nn.Tensor(k), mask)
    assert np.all(a.data[:, 3:] == 0) and np.allclose(a.data[:, :3], _softmax(np.log(w[:, :3])))


@pytest.mark.parametrize("score", ["dot", "general", "location"])
def test_multiplicative_scores_match_their_closed_forms(score: str) -> None:
    g = np.random.default_rng(1)
    q, k = g.normal(size=(2, 4)), g.normal(size=(2, 5, 4))
    att = MultiplicativeAttention(4, 4, rng=0, score=score, max_len=7)
    if score == "dot":
        z = np.einsum("bsd,bd->bs", k, q)
    elif score == "general":
        assert att.w is not None
        z = np.einsum("bsd,bd->bs", k @ att.w.weight.data, q)
    else:
        assert att.w is not None
        z = (q @ att.w.weight.data)[:, :5]
    _, a = att(nn.Tensor(q), nn.Tensor(k))
    assert np.allclose(a.data, _softmax(z))


def test_multiplicative_attention_errors() -> None:
    with pytest.raises(ValueError, match="score"):
        MultiplicativeAttention(4, 4, score="concat")
    with pytest.raises(ValueError, match="d_query"):
        MultiplicativeAttention(4, 3, score="dot")
    with pytest.raises(ValueError, match="max_len"):
        MultiplicativeAttention(4, 4, score="location")


@pytest.mark.parametrize("score", SEQ2SEQ_SCORES)
def test_every_seq2seq_score_trains_and_decodes(score: str) -> None:
    src = np.random.default_rng(0).integers(0, 4, (6, 5))
    m = Seq2SeqAttention(4, 8, rng=0, score=score, max_len=5)
    opt = nn.Adam(m.parameters(), lr=0.05)
    first = m.loss(src, src).item()
    for _ in range(15):
        opt.zero_grad()
        m.loss(src, src).backward()
        opt.step()
    assert m.loss(src, src).item() < first
    assert m.translate(src, 3).shape == (6, 3) and m(src, m.shift(src)).shape == (6, 5, 4)
    if score == "none":
        with pytest.raises(ValueError, match="alignments"):
            m.alignments(src, src)
    else:
        a = m.alignments(src, src)
        assert a.shape == (6, 5, 5) and np.allclose(a.sum(-1), 1)


def test_shift_prepends_the_start_token_and_bad_scores_raise() -> None:
    m = Seq2SeqAttention(4, 8)
    assert m.shift([[1, 2, 3]]).tolist() == [[4, 1, 2]]
    with pytest.raises(ValueError, match="score"):
        Seq2SeqAttention(4, 8, score="bilinear")
