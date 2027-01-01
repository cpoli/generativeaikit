"""Checkpoints for :mod:`generativeaikit.scaling`: loss tables of the sweeps, never weights.

Every sweep here trains many tiny models once; the gallery examples fit and plot the
tables. Roughly 15 minutes on an M4.

Slugs
-----
``isoflop``
    Shakespeare, 2-layer models, ``d_model`` in 4..64, four compute budgets: a
    :class:`~generativeaikit.scaling.Sweep` (Kaplan 2020, Chinchilla 2022, Porian 2024,
    Sardana 2023).
``data``
    A ``d_model = 32`` model on prefixes of ``U`` unique Shakespeare tokens for several
    step counts (Hestness 2017, Muennighoff 2023).
``modalities``
    Loss against size on text, pixel and arithmetic corpora (Henighan 2020).
``transfer``
    Pretrain on Shakespeare, fine-tune on Shakespeare read backwards, against
    from-scratch training (Hernandez 2021).
``emergence``
    2-digit addition at six sizes: per-token answer probabilities and 16 sampled
    answers per test problem (Wei 2022, Schaeffer 2023, Snell 2024).
``grokking``
    Modular addition with and without weight decay (Power 2022).
``precision``
    Loss added by rounding the trained weights to 3-8 bits, for three sizes and six run
    lengths on Shakespeare (Kumar 2024).
"""

from __future__ import annotations

import time

import numpy as np

from generativeaikit import datasets
from generativeaikit.scaling import (
    LMRun,
    image_corpus,
    isoflop_plan,
    math_corpus,
    quantization_degradation,
    reversed_corpus,
    run_sweep,
    sample_answers,
    score_answers,
    text_corpus,
    train_arithmetic,
    train_grokking,
    train_lm,
)

SIZES = (4, 6, 8, 12, 16, 24, 32, 48, 64)
BUDGETS = (3e9, 1e10, 3e10, 1e11)
DATA_UNIQUE = (4_000, 16_000, 64_000, 256_000, 0)  # 0 = the whole training split
DATA_STEPS = (125, 250, 500, 1000, 2000)
MODALITY_SIZES = (8, 16, 32, 48)
EMERGENCE_SIZES = (4, 8, 12, 16, 24, 32)
SAMPLES = 16
PRECISION_SIZES = (8, 16, 32)
PRECISION_STEPS = (250, 500, 1000, 2000, 4000, 8000)
PRECISION_BITS = (3, 4, 5, 6, 8)


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _best(runs: list[LMRun]) -> LMRun:
    """Early stopping over a grid of run lengths: the run with the lowest validation loss."""
    return min(runs, key=lambda r: r.val_loss)


def _isoflop(seed: int) -> dict[str, np.ndarray]:
    corpus = text_corpus()
    plan = isoflop_plan(SIZES, BUDGETS, corpus.vocab_size)
    s = run_sweep(corpus, plan, log=_log, seed=seed)
    return {
        "params": s.params,
        "tokens": s.tokens,
        "loss": s.loss,
        "budget": s.budget,
        "head_params": s.head_params,
    }


def _data(seed: int) -> dict[str, np.ndarray]:
    corpus = text_corpus()
    rows = []
    for U in DATA_UNIQUE:
        for steps in DATA_STEPS:
            run = train_lm(corpus, 32, steps, unique_tokens=U or None, seed=seed)
            rows.append((U or corpus.train.size, run.tokens, run.val_loss))
            _log(f"data U={U} steps={steps} L={run.val_loss:.4f}")
    t = np.array(rows, dtype=np.float64)
    return {"unique": t[:, 0], "tokens": t[:, 1], "loss": t[:, 2], "params": np.array([25472.0])}


def _modalities(seed: int) -> dict[str, np.ndarray]:
    corpora = {
        "text": text_corpus(),
        "image": image_corpus(seed=seed),
        "math": math_corpus(seed=seed),
    }
    out: dict[str, np.ndarray] = {}
    for name, corpus in corpora.items():
        runs = [train_lm(corpus, d, 1500, seed=seed) for d in MODALITY_SIZES]
        out[f"{name}_params"] = np.array([r.params for r in runs], dtype=np.float64)
        out[f"{name}_loss"] = np.array([r.val_loss for r in runs])
        _log(f"{name}: " + " ".join(f"{r.val_loss:.3f}" for r in runs))
    return out


def _transfer(seed: int) -> dict[str, np.ndarray]:
    source = text_corpus()
    target = reversed_corpus(source)
    sizes = (16, 32, 48)
    data = (1_000, 4_000, 16_000, 64_000)
    steps = (100, 300, 900)
    scratch = np.zeros((len(sizes), len(data)))
    tuned = np.zeros_like(scratch)
    params = np.zeros(len(sizes))
    for i, d in enumerate(sizes):
        pre = train_lm(source, d, 2000, seed=seed)
        params[i] = pre.params
        for j, D in enumerate(data):
            scratch[i, j] = _best(
                [train_lm(target, d, s, unique_tokens=D, seed=seed) for s in steps]
            ).val_loss
            tuned[i, j] = _best(
                [train_lm(target, d, s, unique_tokens=D, init=pre.model, seed=seed) for s in steps]
            ).val_loss
            _log(f"transfer d={d} D={D} scratch={scratch[i, j]:.3f} tuned={tuned[i, j]:.3f}")
    return {
        "params": params,
        "data": np.array(data, dtype=np.float64),
        "scratch": scratch,
        "tuned": tuned,
    }


def _emergence(seed: int) -> dict[str, np.ndarray]:
    train = datasets.arithmetic(8000, 2, seed=seed + 1)
    test = datasets.arithmetic(300, 2, seed=seed + 2)
    prob, tok, params, head = [], [], [], []
    answers, logp = [], []
    for d in EMERGENCE_SIZES:
        model = train_arithmetic(train, d, 3000, seed=seed)
        s = score_answers(model, test)
        a, lp = sample_answers(model, test, SAMPLES, seed=seed)
        prob.append(s.prob)
        tok.append(s.correct)
        params.append(model.non_embedding_parameters())
        head.append(model.num_parameters() - model.non_embedding_parameters())
        answers.append(a)
        logp.append(lp)
        _log(f"emergence d={d} exact={np.mean(np.all(s.correct | ~s.mask, axis=1)):.3f}")
    correct = np.array(
        [
            [[datasets.verify(x, q) for x in row] for row, q in zip(a, test.problems, strict=True)]
            for a in answers
        ]
    )
    return {
        "params": np.array(params, dtype=np.float64),
        "embedding_params": np.array(head, dtype=np.float64),
        "prob": np.stack(prob),
        "correct_token": np.stack(tok),
        "mask": s.mask,
        "answers": np.stack(answers).astype("<U8"),
        "logp": np.stack(logp),
        "solved": correct,
        "problems": np.array(test.problems, dtype="<U8"),
    }


def _grokking(seed: int) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for tag, wd in (("wd1", 1.0), ("wd0", 0.0)):
        run = train_grokking(31, weight_decay=wd, steps=6000, eval_every=50, seed=seed)
        for field in ("steps", "train_acc", "val_acc", "train_loss", "val_loss", "weight_norm"):
            out[f"{tag}_{field}"] = getattr(run, field)
        _log(f"grokking wd={wd}: train@{run.first_step('train')} val@{run.first_step('val')}")
    return out


def _precision(seed: int) -> dict[str, np.ndarray]:
    corpus = text_corpus()
    runs, rows = [], []
    for d in PRECISION_SIZES:
        for steps in PRECISION_STEPS:
            run = train_lm(corpus, d, steps, seed=seed)
            runs.append((run.params, run.tokens, run.val_loss))
            rows.append(quantization_degradation(run.model, corpus, PRECISION_BITS))
            _log(f"precision d={d} steps={steps} loss={run.val_loss:.3f} {np.round(rows[-1], 3)}")
    t = np.array(runs)
    return {
        "params": t[:, 0],
        "tokens": t[:, 1],
        "loss": t[:, 2],
        "bits": np.array(PRECISION_BITS, dtype=np.float64),
        "degradation": np.array(rows),
    }


def build(seed: int) -> dict[str, dict[str, np.ndarray]]:
    """Run every sweep; return ``{slug: {name: array}}`` loss tables."""
    return {
        "grokking": _grokking(seed),
        "emergence": _emergence(seed),
        "modalities": _modalities(seed),
        "transfer": _transfer(seed),
        "data": _data(seed),
        "isoflop": _isoflop(seed),
        "precision": _precision(seed),
    }
