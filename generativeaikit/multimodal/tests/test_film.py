import numpy as np
import pytest

from generativeaikit import datasets as ds
from generativeaikit import neural as nn
from generativeaikit.multimodal.core.base import Questions
from generativeaikit.multimodal.systems.film import (
    FiLMNet,
    film,
    make_questions,
    train_vqa,
    vqa_accuracy,
)
from generativeaikit.multimodal.systems.pairs import CAPTION_WORDS, POSITIONS, SIZES, image_text


def test_film_identity_and_gradcheck():
    rng = np.random.default_rng(0)
    x = nn.Tensor(rng.standard_normal((2, 3, 2, 2)), requires_grad=True)
    g = nn.Tensor(rng.standard_normal((2, 3)), requires_grad=True)
    b = nn.Tensor(rng.standard_normal((2, 3)), requires_grad=True)
    assert np.array_equal(
        film(x, nn.Tensor(np.ones((2, 3))), nn.Tensor(np.zeros((2, 3)))).data, x.data
    )
    assert nn.gradcheck(lambda x, g, b: film(x, g, b).sum(), [x, g, b]).passed


def test_questions_answer_matches_truth():
    d = image_text(100, seed=0)
    q = make_questions(d, per_image=3, seed=1)
    assert len(q.index) == 300 and np.array_equal(q.index[:3], [0, 0, 0])
    values = (ds.SHAPES, ds.COLOURS, SIZES, POSITIONS)
    truth = np.stack([d.shape, d.colour, d.size, d.position], axis=1)
    for i, toks, kind, ans in zip(q.index, q.tokens, q.kind, q.answer, strict=True):
        asked = " ".join(CAPTION_WORDS[t] for t in toks if t != 0)
        assert (asked == values[kind][truth[i, kind]]) == bool(ans)
    with pytest.raises(ValueError):
        make_questions(d, per_image=0)


def _colour_only(q):
    k = q.kind == 1
    return Questions(q.index[k], q.tokens[k], q.kind[k], q.answer[k])


def test_film_beats_question_blind_on_new_images():
    d, test = image_text(300, seed=0), image_text(100, seed=3)
    q, qt = (
        _colour_only(make_questions(d, 8, seed=0)),
        _colour_only(make_questions(test, 8, seed=1)),
    )
    acc = {}
    for c in ("film", "none"):
        m = FiLMNet(channels=6, hidden=6, conditioning=c, seed=0)
        train_vqa(m, d, q, steps=150, batch=16, lr=1e-2)
        acc[c] = vqa_accuracy(m, test, qt)[0]
    assert acc["none"] < 0.62 and acc["film"] > 0.75


def test_concat_and_errors():
    d = image_text(8, seed=0)
    q = make_questions(d, seed=0)
    m = FiLMNet(channels=4, hidden=4, conditioning="concat")
    assert len(train_vqa(m, d, q, steps=2, batch=4).losses) == 2
    one = make_questions(image_text(1, seed=0), seed=0)
    assert np.isnan(vqa_accuracy(m, image_text(1, seed=0), one)).sum() == 3
    with pytest.raises(ValueError):
        FiLMNet(conditioning="add")
