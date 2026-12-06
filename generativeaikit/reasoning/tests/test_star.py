"""STaR: fine-tune on the model's own correct rationales."""

from generativeaikit.reasoning.systems import formats as F
from generativeaikit.reasoning.systems.star import star


def test_star_restores_the_start_each_iteration(tiny_lm):
    model = tiny_lm()
    start = {k: v.copy() for k, v in model.state_dict().items()}
    seeds = F.addition(8, 1, "scratchpad", seed=0)
    problems = F.addition(6, 1, seed=1)[0]
    h = star(model, *seeds, problems, problems[:3], iterations=2, steps=2, seed=0, max_new=16)
    assert h.accuracy.shape == (3,) and h.kept.shape == (2,)
    assert all(0 <= k <= len(problems) for k in h.kept)
    assert any((model.state_dict()[k] != v).any() for k, v in start.items())
