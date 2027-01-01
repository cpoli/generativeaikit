"""Training and batched decoding of the tiny language models."""

import numpy as np
import pytest

from generativeaikit import neural
from generativeaikit.reasoning.systems import formats as F
from generativeaikit.reasoning.systems import lm


def _naive_greedy(model, prompt, max_new):
    ids = list(F.encode(prompt))
    out = ""
    with neural.no_grad():
        for _ in range(max_new):
            t = int(model(np.array([ids])).data[0, -1].argmax())
            out += F.VOCAB[t]
            if F.VOCAB[t] == ".":
                break
            ids.append(t)
    return out


def test_make_lm_has_the_tiny_25k_shape():
    model = lm.make_lm(seed=0)
    cfg = neural.TINY_25K
    assert (model.config.d_model, model.config.n_layers) == (cfg.d_model, cfg.n_layers)
    assert model.non_embedding_parameters() == 25472


def test_batched_cached_decoding_equals_naive_recompute(tiny_lm):
    model = tiny_lm(context=20, seed=1)
    prompts = ["12+3=", "4+5=", "99+1=", "1+2="]
    out = lm.complete(model, prompts, max_new=8)
    assert out == tuple(_naive_greedy(model, p, 8) for p in prompts)
    assert model.training  # the training flag is restored


def test_complete_errors(tiny_lm):
    model = tiny_lm(context=8)
    with pytest.raises(ValueError, match="exceeds the context"):
        lm.complete(model, ["123+456="], max_new=4)
    with pytest.raises(ValueError, match="non-empty"):
        lm.complete(model, [""], max_new=2)
    with pytest.raises(ValueError, match="temperature"):
        lm.complete(model, ["1+2="], max_new=2, temperature=-1.0)


def test_sampling_is_seeded_and_processor_is_applied(tiny_lm):
    model = tiny_lm()
    a = lm.complete(model, ["1+2="] * 4, max_new=5, temperature=1.0, seed=3)
    assert a == lm.complete(model, ["1+2="] * 4, max_new=5, temperature=1.0, seed=3)

    def stop(texts, logits):
        logits[:] = -np.inf
        logits[:, F.VOCAB.index(".")] = 0.0
        return logits

    assert lm.complete(model, ["1+2=", "10+2="], max_new=5, processor=stop) == (".", ".")


def test_sampler_follows_the_softmax():
    rng = np.random.default_rng(0)
    logits = np.log(np.array([[0.2, 0.3, 0.5]] * 20000))
    freq = np.bincount(lm._sample(logits, 1.0, rng), minlength=3) / 20000
    assert np.allclose(freq, [0.2, 0.3, 0.5], atol=0.02)


def test_sequence_logprob_is_the_sum_of_token_logprobs(tiny_lm):
    model = tiny_lm(seed=2)
    lp = lm.sequence_logprob(model, ["1+2=", "10+5="], ["3.", "15."])
    with neural.no_grad():
        logp = neural.log_softmax(model(np.array([F.encode("10+5=15")]))).data[0]
    manual = logp[4, F.VOCAB.index("1")] + logp[5, F.VOCAB.index("5")] + logp[6, F.VOCAB.index(".")]
    assert abs(lp[1] - manual) < 1e-10


def test_fit_lowers_the_loss(tiny_lm):
    model = tiny_lm(context=12)
    data = F.examples(*F.addition(64, 1, seed=0))
    out = lm.fit(model, data, steps=30, batch=16, seed=0)
    assert out.losses[-5:].mean() < out.losses[:5].mean()


def test_complete_without_a_limit_fills_the_context(tiny_lm):
    model = tiny_lm(context=12)
    out = lm.complete(
        model, ["3+4=", "12+34=", "123456+12345"], max_new=None, temperature=1.0, seed=0
    )
    assert [len(c) for c in out if "." not in c] == [
        12 - n for n, c in zip((4, 6, 12), out, strict=True) if "." not in c
    ]
    assert out[2] == ""
    with pytest.raises(ValueError, match="exceeds the context"):
        lm.complete(model, ["1234567+12345="], max_new=None)
