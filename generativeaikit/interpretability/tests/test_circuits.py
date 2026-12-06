"""Circuit readings agree with the forward pass and with hand-computed values."""

import numpy as np
import pytest

from generativeaikit.interpretability import (
    composition_score,
    composition_scores,
    copying_score,
    head_weights,
    induction_scores,
    ov_circuit,
    path_logits,
    previous_token_scores,
    qk_circuit,
    run_with_cache,
)


def test_path_logits_sum_to_the_logits(attn_only):
    ids = np.array([[1, 2, 3, 1, 2], [0, 4, 4, 5, 6]])
    paths = path_logits(attn_only, ids)
    assert len(paths) == 1 + 2 + 2 + 4
    assert np.allclose(sum(paths.values()), attn_only(ids).data)
    assert "L0H1>L1H0" in paths


def test_path_logits_needs_attention_only(full):
    with pytest.raises(ValueError):
        path_logits(full, np.array([[1, 2]]))


def test_qk_and_ov_circuits(attn_only):
    E = attn_only.tok.weight.data
    Wq, Wk, Wv, Wo = head_weights(attn_only.blocks[1].attn)
    qk = qk_circuit(attn_only, 1, 0)
    assert qk.shape == (7, 7)
    assert abs(qk[2, 3] - (E[2] @ Wq[0]) @ (E[3] @ Wk[0])) < 1e-10
    ov = ov_circuit(attn_only, 1, 0)
    assert np.allclose(ov[4], E[4] @ Wv[0] @ Wo[0] @ attn_only.unembed.weight.data)


def test_copying_and_composition_scores(attn_only):
    assert abs(copying_score(np.diag([1.0, 2.0])) - 1.0) < 1e-10
    assert abs(copying_score(np.diag([1.0, -1.0]))) < 1e-10
    a = np.array([[1.0, 0.0], [0.0, 0.0]])
    assert abs(composition_score(a, a) - 1.0) < 1e-10
    assert abs(composition_score(a, np.array([[0.0, 0.0], [0.0, 1.0]]))) < 1e-10
    for kind in "qkv":
        s = composition_scores(attn_only, kind)
        assert s.shape == (2, 2) and np.all((s >= 0) & (s <= 1))
    _, _, Wv1, Wo1 = head_weights(attn_only.blocks[0].attn)
    Wq2, Wk2, _, _ = head_weights(attn_only.blocks[1].attn)
    k = composition_score(Wv1[1] @ Wo1[1], (Wq2[0] @ Wk2[0].T).T)
    assert abs(composition_scores(attn_only, "k")[1, 0] - k) < 1e-10
    with pytest.raises(ValueError):
        composition_scores(attn_only, "x")


def test_head_scores_on_hand_patterns(attn_only):
    T = 6
    prev = np.zeros((1, 1, T, T))
    prev[0, 0, 0, 0] = 1.0
    prev[0, 0, np.arange(1, T), np.arange(T - 1)] = 1.0
    assert previous_token_scores(prev).tolist() == [1.0]
    ind = np.zeros((1, 1, T, T))
    q = np.arange(3, T)
    ind[0, 0, q, q - 2] = 1.0
    assert induction_scores(ind, 3).tolist() == [1.0]
    _, cache = run_with_cache(attn_only, np.array([[1, 2, 3, 1, 2, 3]]))
    s = previous_token_scores(cache["blocks.0.attn.hook_pattern"])
    assert s.shape == (2,) and np.all((s >= 0) & (s <= 1))
