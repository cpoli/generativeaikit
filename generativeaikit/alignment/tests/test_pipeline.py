"""The addition world: text codes, prompts, corpora, rewards, sampling, preferences, RM."""

import numpy as np
import pytest

from generativeaikit import neural as nn
from generativeaikit.alignment import (
    ALIGNMENT_GPT,
    CHECKPOINTS,
    STOP,
    VOCAB,
    BradleyTerryFit,
    RewardModel,
    addition_corpus,
    addition_prompts,
    bradley_terry_probability,
    checkpoint_state,
    collect_preferences,
    decode,
    demonstrations,
    encode,
    final_answer,
    fit_bradley_terry,
    format_reward,
    gather_logprobs,
    gold_reward,
    load_policy,
    load_reward_model,
    masked_lm_loss,
    preference_loss,
    pretrain,
    problem_sum,
    response_text,
    reward_accuracy,
    sample,
    scratchpad_text,
    sequence_logprobs,
    simulate_comparisons,
    simulated_human,
    slip,
    token_logprobs,
    train_reward_model,
    verifiable_reward,
)
from generativeaikit.alignment.tests.conftest import TINY

# --- text and prompts --------------------------------------------------------------------


def test_encode_decode_round_trip():
    ids = encode(["12+3=", "7."], width=6)
    assert ids.shape == (2, 6) and ids[1, -1] == STOP and VOCAB == 17
    assert decode(ids[0]) == "12+3=."
    assert response_text(ids[1]) == "7." and response_text([1, 2]) == "12"
    assert encode([]).shape == (0, 0)


@pytest.mark.parametrize(("texts", "width"), [(["a"], None), (["123"], 2)])
def test_encode_failures(texts, width):
    with pytest.raises(ValueError):
        encode(texts, width)


def test_scratchpad_and_slip():
    assert scratchpad_text(7, 45) == "[7+5+0=12,0+4+1=5]52."
    assert scratchpad_text(999, 1) == "[9+1+0=10,9+0+1=10,9+0+1=10]1000."
    out = slip(np.array([0, 3, 5, 9] * 25), np.random.default_rng(1))
    assert (out >= 0).all() and np.isin(np.abs(out - [0, 3, 5, 9] * 25), [1, 10]).all()


def test_addition_prompts():
    p = addition_prompts(5, digits=2, seed=3)
    assert len(p) == 5 and p.tokens.shape == (5, 6)
    assert all(problem_sum(q) == c for q, c in zip(p.problems, p.c, strict=True))
    h = addition_prompts(5, digits=2, hint=True, seed=3)
    assert decode(h.tokens[0]) == f"{int(h.c[0]):03d}=" + h.problems[0]
    for n, digits in [(0, 3), (2, 4)]:
        with pytest.raises(ValueError):
            addition_prompts(n, digits)


def test_addition_corpus_mixture():
    data = addition_corpus(400, scratchpad=0.5, noise=1.0, hints=1.0, seed=2)
    pads = [t for t in data.texts if "[" in t]
    assert 150 < len(pads) < 250
    assert all(final_answer(t.split("=", 2)[2]) == problem_sum(t[5:13]) for t in pads)
    direct = [t for t in data.texts if "[" not in t]
    assert all(final_answer(t.split("=", 2)[2]) != problem_sum(t[5:13]) for t in direct)
    # the mask covers exactly the responses
    assert all(
        decode(row[m]) == t.split("=", 2)[2]
        for row, m, t in zip(data.tokens[:20], data.mask[:20], data.texts[:20], strict=True)
    )
    for kwargs in [{"scratchpad": 1.5}, {"noise": -0.1}, {"hints": 2.0}]:
        with pytest.raises(ValueError):
            addition_corpus(4, **kwargs)


def test_demonstrations():
    p = addition_prompts(4, seed=0)
    assert all("[" in t for t in demonstrations(p, "scratchpad").texts)
    mixed = demonstrations(p, "mixed").texts
    assert ["[" in t for t in mixed] == [True, False, True, False]
    with pytest.raises(ValueError):
        demonstrations(p, "poem")


# --- rewards -----------------------------------------------------------------------------


def test_rewards():
    probs = ["007+045="] * 5
    resp = ["52.", "[7+5+0=12,0+4+1=5]52.", "62.", "[7+5", "5x."]
    assert [final_answer(r) for r in resp] == [52, 52, 62, None, None]
    g = gold_reward(resp, probs, scale=10.0)
    assert np.allclose(g, [1.0, 1.0, np.exp(-1.0), 0.0, 0.0])
    assert verifiable_reward(resp, probs).tolist() == [1.0, 1.0, 0.0, 0.0, 0.0]
    assert format_reward(resp).tolist() == [0.0, 1.0, 0.0, 0.0, 0.0]
    with pytest.raises(ValueError):
        gold_reward(resp, probs, scale=0.0)


# --- language model and sampling --------------------------------------------------------


def test_gather_and_sequence_logprobs(tiny):
    ids = encode(["1+2=3."])
    lp = token_logprobs(tiny, ids)
    assert lp.shape == ids.shape and lp.data[0, 0] == 0.0
    full = nn.log_softmax(tiny(ids[:, :-1])).data[0]
    assert np.allclose(lp.data[0, 1:], full[np.arange(5), ids[0, 1:]])
    mask = np.array([[0, 0, 0, 0, 1, 1]], dtype=bool)
    assert np.allclose(sequence_logprobs(tiny, ids, mask).data, lp.data[0, 4:].sum())
    x = nn.Tensor(np.random.default_rng(0).normal(size=(2, 3)), requires_grad=True)
    assert nn.gradcheck(lambda t: gather_logprobs(t, [0, 2]).sum(), [x]).passed


def test_masked_lm_loss_and_pretrain(tiny):
    data = demonstrations(addition_prompts(32, digits=1, seed=0), width=12)
    before = masked_lm_loss(tiny, data.tokens, data.mask).item()
    result = pretrain(tiny, data, steps=40, batch=16, lr=1e-2)
    assert len(result.losses) == 40
    assert masked_lm_loss(tiny, data.tokens, data.mask).item() < before
    with pytest.raises(ValueError):
        masked_lm_loss(tiny, data.tokens, np.zeros(data.mask.shape))


def test_sample_masks_after_stop(tiny):
    p = addition_prompts(6, digits=1, seed=0)
    roll = sample(tiny, p.tokens, 8, np.random.default_rng(0), temperature=2.0)
    P = roll.prompt_length
    assert P == 4 and roll.tokens.shape == (6, 12)
    for row, m, r in zip(roll.tokens, roll.mask, roll.responses, strict=True):
        n = int(m.sum())
        assert m[P : P + n].all() and response_text(row[P:]) == r
        assert len(r) == n or (r.endswith(".") and len(r) == n)
    assert np.all(roll.lengths == roll.mask.sum(axis=1))
    # the stored log-probabilities are those of the tempered policy
    lp = nn.log_softmax(tiny(roll.tokens[:, :-1]) / 2.0).data
    want = np.take_along_axis(lp, roll.tokens[:, 1:, None], axis=2)[..., 0]
    assert np.allclose((want * roll.mask[:, 1:])[:, P - 1 :], roll.logprobs[:, P:])


class _AlwaysStop:
    """A stub policy whose next token is always ``"."``."""

    config = TINY

    def new_cache(self):
        return None

    def __call__(self, ids, cache=None):
        logits = np.full((*np.shape(ids), VOCAB), -50.0)
        logits[..., STOP] = 0.0
        return nn.Tensor(logits)


def test_sample_stops_early_when_every_row_ends():
    roll = sample(_AlwaysStop(), encode(["1+2="] * 3), 5, np.random.default_rng(0))
    assert roll.lengths.tolist() == [1, 1, 1] and roll.responses == (".",) * 3
    assert np.allclose(roll.logprobs[:, 4], 0.0, atol=1e-12)


@pytest.mark.parametrize(("max_new", "temp"), [(0, 1.0), (4, 0.0), (60, 1.0)])
def test_sample_failures(tiny, max_new, temp):
    with pytest.raises(ValueError):
        sample(tiny, encode(["1+2="]), max_new, np.random.default_rng(0), temp)


# --- Bradley-Terry and preferences -------------------------------------------------------


def test_bradley_terry_recovers_strengths():
    true = np.array([-1.0, 0.0, 1.5])
    fit = fit_bradley_terry(simulate_comparisons(true, 20000, seed=0))
    assert isinstance(fit, BradleyTerryFit) and fit.iterations > 1
    assert np.allclose(fit.scores - fit.scores.mean(), true - true.mean(), atol=0.08)
    assert abs(fit.probability(2, 0) - bradley_terry_probability(1.5, -1.0)) < 0.02
    exact = fit_bradley_terry([[0, 3], [1, 0]], iterations=2000)
    assert abs(exact.probability(0, 1) - 0.75) < 1e-10 and exact.log_likelihood < 0
    assert fit_bradley_terry([[0, 3], [1, 0]], iterations=1).iterations == 1


@pytest.mark.parametrize("wins", [[[0, 1, 1]], [[0, -1], [1, 0]], [[0, 0], [1, 0]], [[1]]])
def test_fit_bradley_terry_failures(wins):
    with pytest.raises(ValueError):
        fit_bradley_terry(wins)


@pytest.mark.parametrize(("scores", "n"), [([1.0], 5), ([0.0, 1.0], 0), ([0.0, 1.0], 2.5)])
def test_simulate_comparisons_failures(scores, n):
    with pytest.raises(ValueError):
        simulate_comparisons(scores, n)


def test_simulated_human_follows_gold():
    label = simulated_human(temperature=0.01)
    probs = ["007+045="] * 200
    out = label(probs, ["52."] * 200, ["99."] * 200, np.random.default_rng(0))
    assert out.all()
    coin = simulated_human(temperature=1e6)(
        probs, ["52."] * 200, ["99."] * 200, np.random.default_rng(0)
    )
    assert 60 < coin.sum() < 140
    with pytest.raises(ValueError):
        simulated_human(0.0)


def _pairs(tiny, n=16, labeller=None):
    return collect_preferences(
        tiny, addition_prompts(n, digits=1, seed=0), labeller, max_new=6, temperature=1.5, seed=1
    )


def test_collect_preferences(tiny):
    pairs = _pairs(tiny)
    assert len(pairs) == 16 and pairs.chosen.shape == (16, TINY.context)
    assert np.allclose(pairs.chosen_gold, gold_reward(pairs.chosen_text, pairs.problems))
    always_a = _pairs(tiny, labeller=lambda p, a, b, rng: np.ones(len(p), dtype=bool))
    always_b = _pairs(tiny, labeller=lambda p, a, b, rng: np.zeros(len(p), dtype=bool))
    assert always_a.chosen_text == always_b.rejected_text
    assert always_a.rejected_text == always_b.chosen_text
    acc = pairs.label_accuracy
    diff = pairs.chosen_gold - pairs.rejected_gold
    assert abs(acc - np.mean((diff > 0) + 0.5 * (diff == 0))) < 1e-12


# --- reward model ------------------------------------------------------------------------


def test_reward_model_reads_last_response_token(tiny):
    rm = RewardModel.from_policy(tiny, seed=0)
    ids = encode(["1+2=3.", "1+2=3."])
    m = np.array([[0, 0, 0, 0, 1, 1], [0, 0, 0, 0, 1, 0]], dtype=bool)
    r = rm(ids, m).data
    assert r.shape == (2,)
    # padding beyond the last response token is ignored
    assert np.allclose(rm(ids[1:, :5], m[1:, :5]).data, r[1])
    assert np.allclose(rm.score(["3."], ["1+2="]), r[0])
    with pytest.raises(ValueError):
        rm(ids, np.zeros_like(m))


def test_reward_model_with_sinusoidal_positions():
    rm = RewardModel(TINY)
    rm.body = nn.TinyGPT(VOCAB, 16, 1, 2, 48, positions="sinusoidal")
    assert rm(encode(["1+2=3."]), np.array([[0, 0, 0, 0, 1, 1]], dtype=bool)).shape == (1,)


def test_preference_loss_and_training(tiny):
    pairs = _pairs(tiny, n=24)
    rm = RewardModel.from_policy(tiny)
    margin = rm(pairs.chosen, pairs.chosen_mask).data - rm(pairs.rejected, pairs.rejected_mask).data
    assert abs(preference_loss(rm, pairs).item() - np.mean(np.log1p(np.exp(-margin)))) < 1e-10
    train_reward_model(rm, pairs, steps=30, batch=8, lr=3e-3)
    assert reward_accuracy(rm, pairs) > 0.6
    assert 0.0 <= reward_accuracy(rm, pairs, gold=True) <= 1.0


def test_reward_accuracy_counts_ties_half(tiny):
    pairs = _pairs(tiny, n=8)
    rm = RewardModel.from_policy(tiny)
    rm.value.weight.data[:] = 0.0
    assert abs(reward_accuracy(rm, pairs) - 0.5) < 1e-12


# --- checkpoints -------------------------------------------------------------------------


def test_bundled_checkpoints():
    assert CHECKPOINTS == ("base", "sft", "rm")
    assert load_policy("base").num_parameters() == load_policy().num_parameters() == 27552
    assert load_policy().config == ALIGNMENT_GPT
    rm = load_reward_model()
    assert rm.score(["52.", "99."], ["007+045="] * 2).shape == (2,)
    for bad in [lambda: load_policy("rm"), lambda: checkpoint_state("nope")]:
        with pytest.raises(ValueError):
            bad()
