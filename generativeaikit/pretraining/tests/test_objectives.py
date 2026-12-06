import numpy as np
import pytest

from generativeaikit import pretraining as pt

S = pt.special_tokens(10, 4)
IDS = np.random.default_rng(0).integers(0, 10, size=(4, 20))


def test_causal_lm_shifts_by_one() -> None:
    b = pt.causal_lm(IDS)
    assert np.array_equal(b.inputs[:, 1:], b.targets[:, :-1])
    assert b.predicted_fraction == 1.0
    with pytest.raises(ValueError, match="at least 2"):
        pt.causal_lm(IDS[:, :1])


def test_mask_tokens_80_10_10() -> None:
    ids = np.random.default_rng(1).integers(0, 10, size=(200, 50))
    b = pt.mask_tokens(ids, S, rate=0.2, seed=0)
    chosen = b.targets != pt.IGNORE
    assert np.all(chosen.sum(axis=1) == 10)
    assert np.array_equal(b.targets[chosen], ids[chosen])
    assert np.array_equal(b.inputs[~chosen], ids[~chosen])
    masked = np.mean(b.inputs[chosen] == S.mask)
    kept = np.mean(b.inputs[chosen] == ids[chosen])
    assert abs(masked - 0.8) < 0.02
    assert abs(kept - 0.1 - 0.1 / 10) < 0.02  # unchanged, plus random swaps hitting the original


def test_random_spans_layout() -> None:
    rng = np.random.default_rng(0)
    for _ in range(20):
        m = pt.random_spans(30, 9, 3, rng)
        assert m.sum() == 9 and m[0] == 0
        assert (np.diff(m) == 1).sum() == 3
    with pytest.raises(ValueError, match="one noise and one clean"):
        pt.random_spans(5, 2, 3, rng)


def test_span_corruption_reconstructs_the_window() -> None:
    b = pt.span_corruption(IDS, S, rate=0.3, mean_span=2, seed=0)
    L = IDS.shape[1]
    noise, n_spans = 6, 3
    assert b.inputs.shape == (4, L + 2 * n_spans - 1)
    for row, inp, tgt in zip(IDS, b.inputs, b.targets, strict=True):
        seq = np.concatenate([inp, tgt[-1:]])
        prefix, target = seq[: L - noise + n_spans], seq[L - noise + n_spans :]
        out, spans, j = [], {}, 0
        while j < len(target):
            sentinel, j = target[j], j + 1
            spans[sentinel] = []
            while j < len(target) and target[j] not in S.sentinels:
                spans[sentinel].append(target[j])
                j += 1
        for t in prefix:
            out += spans[t] if t in S.sentinels else [t]
        assert out == row.tolist()
        assert np.all(tgt[: L - noise + n_spans - 1] == pt.IGNORE)
    with pytest.raises(ValueError, match="sentinels"):
        pt.span_corruption(IDS, pt.special_tokens(10, 1), rate=0.5, mean_span=1)


def test_fill_in_the_middle_is_a_permutation() -> None:
    b = pt.fill_in_the_middle(IDS, S, rate=1.0, seed=0)
    seq = np.concatenate([b.inputs, b.targets[:, -1:]], axis=1)
    for row, out in zip(IDS, seq, strict=True):
        p, s, m = (
            np.flatnonzero(out == S.prefix)[0],
            np.flatnonzero(out == S.suffix)[0],
            np.flatnonzero(out == S.middle)[0],
        )
        assert p == 0 < s < m
        doc = np.concatenate([out[1:s], out[m + 1 :], out[s + 1 : m]])
        assert np.array_equal(doc, row[:-3])
    assert np.array_equal(pt.fill_in_the_middle(IDS, S, rate=0.0).inputs, IDS[:, :-1])


def test_multi_token_targets_and_loss() -> None:
    b = pt.multi_token_targets(IDS, 3)
    for j in range(3):
        assert np.array_equal(b.targets[:, :, j], IDS[:, j + 1 : j + 18])
    m = pt.TinyTransformer(10, 8, 1, 2, 20, n_future=3, seed=0)
    losses = pt.multi_token_loss(m, b)
    assert len(losses) == 3 and all(abs(x.item() - np.log(10)) < 0.1 for x in losses)
    assert (
        abs(
            losses[0].item()
            - pt.objective_loss(m, pt.ObjectiveBatch(b.inputs, b.targets[..., 0])).item()
        )
        < 1e-10
    )
    with pytest.raises(ValueError, match="heads"):
        pt.multi_token_loss(pt.TinyTransformer(10, 8, 1, 2, 20, seed=0), b)


def test_objective_loss_ignores_unscored_positions() -> None:
    m = pt.TinyTransformer(S.size, 8, 1, 2, 20, causal=False, seed=0)
    b = pt.mask_tokens(IDS, S, seed=0)
    logits = m(b.inputs).data
    logp = logits - np.log(np.exp(logits).sum(-1, keepdims=True))
    keep = b.targets != pt.IGNORE
    expected = -logp[keep, b.targets[keep]].mean()
    assert abs(pt.objective_loss(m, b).item() - expected) < 1e-10


def test_electra_loss() -> None:
    gen = pt.TinyTransformer(S.size, 8, 1, 2, 20, causal=False, seed=0)
    disc = pt.TinyTransformer(S.size, 8, 1, 2, 20, causal=False, out=1, seed=1)
    out = pt.electra_loss(gen, disc, IDS, S, rate=0.3, weight=10.0, seed=0)
    assert abs(out.total.item() - (out.mlm + 10.0 * out.detection)) < 1e-10
    assert 0 < out.replaced <= 0.3
    assert abs(out.detection - np.log(2)) < 0.05
    out.total.backward()
    assert gen.heads[0].weight.grad is not None and disc.heads[0].weight.grad is not None
    with pytest.raises(ValueError, match="out=1"):
        pt.electra_loss(gen, gen, IDS, S)
