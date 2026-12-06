import numpy as np
import pytest

from generativeaikit import neural as nn
from generativeaikit import pretraining as pt


def test_insert_copies() -> None:
    text = "".join(f"line {i}\n" for i in range(20))
    out = pt.insert_copies(text, "SECRET\n", 5, seed=0)
    assert out.count("SECRET\n") == 5
    assert out.replace("SECRET\n", "") == text
    assert pt.insert_copies(text, "X\n", 0) == text
    with pytest.raises(ValueError, match="one line"):
        pt.insert_copies("", "X", 1)


class Copier(nn.Module):
    """Predicts the token after ``t`` as ``(t + 1) % 5``."""

    def forward(self, ids: np.ndarray) -> nn.Tensor:
        return nn.Tensor(np.eye(5)[(ids + 1) % 5])


def test_greedy_extraction() -> None:
    prompts = np.array([[0, 1], [2, 3]])
    assert pt.greedy_continue(Copier(), prompts, 3, 1).tolist() == [[2, 3, 4], [4, 0, 1]]
    out = pt.extraction(Copier(), prompts, np.array([[2, 3, 4], [4, 0, 0]]), 2)
    assert out.exact.tolist() == [True, False]
    assert np.allclose(out.matched, [1, 2 / 3]) and out.rate == 0.5
    with pytest.raises(ValueError, match="rows"):
        pt.extraction(Copier(), prompts, np.zeros((1, 2), dtype=int), 2)


def test_dedup_matches_brute_force() -> None:
    rng = np.random.default_rng(0)
    for _ in range(20):
        text = "".join(rng.choice(list("ab"), size=30))
        k = 5
        out = pt.dedup_exact(text, k)
        drop = np.zeros(len(text), bool)
        for i in range(len(text) - k + 1):
            if text[i : i + k] in text[: i + k - 1]:
                drop[i : i + k] = True
        assert out.removed == drop.sum()
        assert out.text == "".join(c for c, d in zip(text, drop, strict=True) if not d)
    assert pt.dedup_exact("abc", 5).spans.shape == (0, 2)
