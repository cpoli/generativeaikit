import numpy as np
import pytest

from generativeaikit import neural as nn
from generativeaikit import pretraining as pt

SPECIALS = pt.special_tokens(20)


def _parameter(value: np.ndarray, grad: np.ndarray) -> nn.Tensor:
    p = nn.Tensor(value.copy(), requires_grad=True)
    p.grad = grad.copy()
    return p


def test_lars_step_matches_the_formula() -> None:
    rng = np.random.default_rng(0)
    w, g = rng.normal(size=(4, 3)), rng.normal(size=(4, 3))
    p = _parameter(w, g)
    opt = pt.LARS([p], lr=2.0, momentum=0.5, weight_decay=0.1, trust=0.01)
    d = g + 0.1 * w
    rate = 0.01 * np.linalg.norm(w) / (np.linalg.norm(g) + 0.1 * np.linalg.norm(w))
    opt.step()
    assert np.allclose(w - p.data, 2.0 * rate * d)
    opt.step()
    assert np.linalg.norm(w - p.data) > 2.4 * rate * np.linalg.norm(d)


def test_lars_and_lamb_ignore_the_scale_of_the_gradient() -> None:
    rng = np.random.default_rng(1)
    w, g = rng.normal(size=(5, 2)), rng.normal(size=(5, 2))
    for make in (
        lambda p: pt.LARS([p], lr=10),
        lambda p: pt.LAMB([p], lr=0.01, eps=1e-12, weight_decay=0.0),
    ):
        small, large = _parameter(w, g), _parameter(w, 1000 * g)
        make(small).step()
        make(large).step()
        assert np.allclose(small.data, large.data)
        assert np.isclose(np.linalg.norm(small.data - w), 0.01 * np.linalg.norm(w))


def test_layerwise_optimizers_with_zero_weights_and_bad_arguments() -> None:
    for make in (pt.LARS, pt.LAMB):
        p = _parameter(np.zeros(3), np.ones(3))
        make([p], lr=0.1).step()
        assert np.all(np.isfinite(p.data)) and np.all(p.data < 0)
        with pytest.raises(ValueError, match="weight_decay must be nonnegative"):
            make([p], weight_decay=-1.0)
    with pytest.raises(ValueError, match="momentum"):
        pt.LARS([p], momentum=1.0)
    with pytest.raises(ValueError, match="betas"):
        pt.LAMB([p], betas=(0.9, 1.0))


def test_prefix_lm_predicts_only_after_the_prefix() -> None:
    ids = np.random.default_rng(0).integers(0, 20, (50, 24))
    batch = pt.prefix_lm(ids, seed=0)
    causal = pt.causal_lm(ids)
    assert np.array_equal(batch.inputs, causal.inputs)
    weights = (batch.targets == causal.targets).astype(int)
    assert np.all(np.diff(weights, axis=1) >= 0) and np.all(batch.targets[weights == 0] < 0)
    counts = weights.sum(1)
    assert counts.min() >= 5 and counts.max() <= 19 and len(set(counts)) > 3
    with pytest.raises(ValueError, match="exceeds max_prefix"):
        pt.prefix_lm(ids, min_prefix=0.8, max_prefix=0.2)


def test_text_infilling_ends_with_the_original() -> None:
    ids = np.random.default_rng(0).integers(0, 20, (6, 24))
    batch = pt.text_infilling(ids, SPECIALS, seed=0)
    for row, tokens in zip(batch.inputs, ids, strict=True):
        start = int(np.flatnonzero(row == SPECIALS.middle)[0]) + 1
        copied = row[start : start + len(tokens) - 1]
        assert np.array_equal(copied, tokens[: len(copied)])
        assert start - 1 < len(tokens) + 3


def test_mixture_of_denoisers_marks_its_mode() -> None:
    ids = np.random.default_rng(0).integers(0, 20, (4, 32))
    marks = set()
    for mode in pt.UL2_MODES:
        batch = pt.mixture_of_denoisers(ids, SPECIALS, mode, seed=0)
        first = set(batch.inputs[:, 0].tolist())
        assert len(first) == 1 and first <= set(SPECIALS.sentinels[-3:])
        marks |= first
    assert len(marks) == 3
    with pytest.raises(ValueError, match="mode must be one of"):
        pt.mixture_of_denoisers(ids, SPECIALS, "Q")
    with pytest.raises(ValueError, match="four sentinels"):
        pt.mixture_of_denoisers(ids, pt.special_tokens(20, 3), "R")


def test_web_documents_and_rules() -> None:
    web = pt.web_documents(50, junk=0.5, seed=0)
    assert len(web.texts) == len(web.kinds) == 50 and web.is_prose.sum() == 25
    passes = {
        kind: [
            all(pt.quality_rules(t).values())
            for t, k in zip(web.texts, web.kinds, strict=True)
            if k == kind
        ]
        for kind in set(web.kinds)
    }
    assert not any(passes["table"]) and not any(passes["menu"])
    assert np.mean(passes["prose"]) > 0.8
    assert not any(pt.quality_rules("").values())


def test_ngram_perplexity() -> None:
    uniform = pt.NGramPerplexity(np.arange(5), 5, order=1)
    assert np.isclose(uniform.perplexity(np.array([0, 3, 3])), 5)
    # One bigram by hand: p1(1) = (1 + 2/2) / (2 + 2), then (1 + 2 p1) / (1 + 2).
    lm = pt.NGramPerplexity(np.array([0, 1]), 2, order=2, kappa=2.0)
    p1 = 0.5
    p2 = (1 + 2 * p1) / (1 + 2)
    assert np.isclose(lm.perplexity(np.array([0, 1])), (p1 * p2) ** -0.5)
    with pytest.raises(ValueError, match="64 bits"):
        pt.NGramPerplexity(np.array([0, 1]), 100, order=12)


def test_quality_classifier() -> None:
    train, test = pt.web_documents(200, seed=0), pt.web_documents(200, seed=1)
    clf = pt.QualityClassifier(train.texts, train.is_prose.astype(int))
    score = clf.score(test.texts)
    assert np.mean((score > 0.5) == test.is_prose) > 0.85
    assert clf.score(["", "a"]).shape == (2,)
    with pytest.raises(ValueError, match="labels for"):
        pt.QualityClassifier(["a"], [0, 1])


def test_greedy_pretraining_leaves_the_output_layer_alone() -> None:
    x = np.random.default_rng(0).integers(0, 2, (80, 1)) * np.ones((80, 12))
    net = pt.DeepSigmoidNet([12, 6, 6, 3], seed=0)
    out, hidden = net.out.weight.data.copy(), net.hidden[1].weight.data.copy()
    losses = pt.greedy_pretrain(net, x, steps=60, corruption=0.1)
    assert [len(curve) for curve in losses] == [60, 60]
    assert losses[0][-1] < 0.7 * losses[0][0]
    assert np.array_equal(net.out.weight.data, out)
    assert not np.allclose(net.hidden[1].weight.data, hidden)
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        pt.greedy_pretrain(net, 2 * x)
    with pytest.raises(ValueError, match="hidden layer"):
        pt.DeepSigmoidNet([12, 3])


def test_deep_sigmoid_net_forward_stacks_sigmoid_layers() -> None:
    x = np.random.default_rng(0).random((5, 12))
    net = pt.DeepSigmoidNet([12, 6, 4, 3], seed=0)
    h = x
    for layer in net.hidden:
        h = 1 / (1 + np.exp(-layer(nn.Tensor(h)).data))
    assert np.allclose(net(x).data, net.out(nn.Tensor(h)).data, rtol=1e-6)


def test_few_shot_documents_hold_one_task_each() -> None:
    tasks = pt.task_family(4, 6, seed=0)
    docs = pt.few_shot_documents(30, 3, tasks, seed=1)
    x, y = docs.ids[:, ::2], docs.ids[:, 1::2] - 6
    assert np.array_equal(y, tasks[docs.task[:, None], x])
    assert all(len(set(row)) == 4 for row in x)
    with pytest.raises(ValueError, match="shots and a query need more than"):
        pt.few_shot_documents(2, 6, tasks)


def test_few_shot_accuracy_of_a_perfect_and_a_constant_reader() -> None:
    tasks = pt.task_family(1, 5, seed=0)
    docs = pt.few_shot_documents(400, 2, tasks, seed=0)

    class Reader(nn.Module):
        def __init__(self, table: np.ndarray) -> None:
            super().__init__()
            self.table = table

        def forward(self, ids: np.ndarray) -> nn.Tensor:
            return nn.Tensor(np.eye(10)[self.table[ids]])

    perfect = np.concatenate([5 + tasks[0], np.zeros(5, dtype=int)])
    assert np.allclose(pt.few_shot_accuracy(Reader(perfect), docs), 1)
    assert np.allclose(pt.few_shot_ceiling(docs, tasks), 1)
    constant = pt.few_shot_accuracy(Reader(np.full(10, 5)), docs)
    assert np.allclose(constant, 0.2, atol=0.08)


def test_stories_get_full_marks_and_damage_lowers_them() -> None:
    stories = pt.template_stories(40, seed=0)
    assert stories == pt.template_stories(40, seed=0) and len(set(stories)) == 40
    for story in stories:
        grade = pt.grade_story(story)
        assert np.allclose([grade.spelling, grade.grammar, grade.consistency], 1)
    misspelt = pt.grade_story(stories[0].replace("Once", "Onec"))
    assert misspelt.spelling < 1 and misspelt.grammar < 1
    empty = pt.grade_story("no full stop")
    assert np.allclose([empty.spelling, empty.grammar, empty.consistency], 0, atol=1e-12)
