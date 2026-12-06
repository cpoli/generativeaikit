"""Tests for the image-caption pairs and the DeViSE, CLIP and SigLIP losses."""

import numpy as np
import pytest

from generativeaikit import neural as nn
from generativeaikit.multimodal import (
    CAPTION_WORDS,
    DeViSE,
    DualEncoder,
    attribute_scores,
    candidate_tokens,
    clip_loss,
    decode_captions,
    devise_loss,
    encode_captions,
    image_text,
    label_vectors,
    normalize,
    parse_caption,
    retrieval_accuracy,
    siglip_loss,
    train_dual_encoder,
)


@pytest.fixture(scope="module")
def data():
    return image_text(300, seed=0)


def test_captions_round_trip_and_parse(data):
    assert decode_captions(data.tokens) == data.captions
    for i in range(20):
        a = parse_caption(data.captions[i])
        assert a is not None
        assert a["colour"] == ("red", "green", "blue", "yellow", "magenta", "cyan")[data.colour[i]]
    assert data.tokens.max() < len(CAPTION_WORDS)


def test_decode_skips_specials_and_stops_at_eos():
    ids = np.array([[1, 3, 0, 4, 2, 5]])
    assert decode_captions(ids) == ("a in",)


@pytest.mark.parametrize(
    "text",
    [
        "a red circle",
        "the small red circle in the top left",
        "a small red circle at the top left",
        "a huge red circle in the top left",
    ],
)
def test_parse_rejects_off_grammar(text):
    assert parse_caption(text) is None


def test_encode_rejects_unknown_words():
    with pytest.raises(ValueError, match="grammar"):
        encode_captions(["a small red dog in the top left"])


def test_held_out_split(data):
    held = {(0, 0), (1, 1), (2, 2), (3, 3)}
    for c, s, t in zip(data.colour, data.shape, data.train, strict=True):
        assert t == ((int(c), int(s)) not in held)
    assert image_text(50, held_out=(), seed=1).train.all()
    with pytest.raises(ValueError, match="held-out"):
        image_text(5, held_out=(("pink", "circle"),))


def test_attribute_scores_counts_each_attribute(data):
    d = image_text(2, held_out=(), seed=3)
    wrong = parse_caption(d.captions[0])
    swap = "small" if wrong["size"] == "large" else "large"
    got = [d.captions[0].replace(wrong["size"], swap, 1), "nonsense"]
    s = attribute_scores(got, d)
    assert (s.shape, s.colour, s.size, s.exact) == (0.5, 0.5, 0.0, 0.0)
    with pytest.raises(ValueError, match="length"):
        attribute_scores(["x"], d)


def test_candidates_contain_the_true_caption(data):
    c = candidate_tokens(data)
    assert c.shape == (300, 24, 10)
    assert (c[np.arange(300), data.combination] == data.tokens).all()
    assert len({tuple(r) for r in c[0]}) == 24


def test_clip_loss_closed_forms():
    rng = np.random.default_rng(0)
    x = normalize(nn.Tensor(rng.normal(size=(5, 3))))
    assert abs(clip_loss(x, x, 0.0).item() - np.log(5)) < 1e-12
    # perfectly separated pairs at a large scale give a loss near zero
    e = nn.Tensor(np.eye(4))
    assert clip_loss(e, e, 50.0).item() < 1e-12
    # symmetric: swapping the roles of images and texts leaves it unchanged
    y = normalize(nn.Tensor(rng.normal(size=(5, 3))))
    assert abs(clip_loss(x, y, 3.0).item() - clip_loss(y, x, 3.0).item()) < 1e-12


def test_siglip_loss_matches_a_direct_sum():
    rng = np.random.default_rng(1)
    x = normalize(nn.Tensor(rng.normal(size=(4, 3))))
    y = normalize(nn.Tensor(rng.normal(size=(4, 3))))
    t, b = 5.0, -2.0
    logits = t * x.data @ y.data.T + b
    z = 2 * np.eye(4) - 1
    want = np.sum(np.log1p(np.exp(-z * logits))) / 4
    assert abs(siglip_loss(x, y, t, b).item() - want) < 1e-10


def test_contrastive_losses_pass_gradcheck():
    rng = np.random.default_rng(2)
    a = nn.Tensor(rng.normal(size=(3, 4)), requires_grad=True)
    b = nn.Tensor(rng.normal(size=(3, 4)), requires_grad=True)
    t = nn.Tensor(np.array(2.0), requires_grad=True)
    bias = nn.Tensor(np.array(-1.0), requires_grad=True)
    assert nn.gradcheck(lambda u, v, s: clip_loss(normalize(u), normalize(v), s), [a, b, t]).passed
    assert nn.gradcheck(
        lambda u, v, s, c: siglip_loss(normalize(u), normalize(v), s, c), [a, b, t, bias]
    ).passed


def test_dual_encoder_rejects_unknown_loss(data):
    with pytest.raises(ValueError, match="kind"):
        DualEncoder(192, 4).loss(data.pixels[:2], data.tokens[:2], "triplet")


@pytest.mark.parametrize("kind", ["clip", "siglip"])
def test_training_generalises_to_held_out_combinations(data, kind):
    model = DualEncoder(192, 16, hidden=32, scale=10.0, seed=0)
    before = retrieval_accuracy(model, data, ~data.train)
    r = train_dual_encoder(model, data, kind, steps=120, batch=24, lr=1e-2, seed=0)
    assert r.losses[-10:].mean() < r.losses[:10].mean()
    held = retrieval_accuracy(model, data, ~data.train)
    assert held > max(before, 0.3)  # chance is 1/24


def test_label_vectors_and_devise_loss():
    L = label_vectors(np.random.default_rng(0).normal(size=(10, 6)))
    assert np.allclose(np.linalg.norm(L, axis=1), 1.0)
    with pytest.raises(ValueError, match="10 rows"):
        label_vectors(np.eye(3))
    # one violated margin: score_j - score_y + m = 0.3 - 0.5 + 0.4
    v = nn.Tensor(np.array([[0.5, 0.3]]))
    assert abs(devise_loss(v, np.eye(2), np.array([0]), margin=0.4).item() - 0.2) < 1e-12
    p = nn.Tensor(np.random.default_rng(1).normal(size=(3, 6)), requires_grad=True)
    assert nn.gradcheck(lambda x: devise_loss(x, L, np.array([0, 5, 9])), [p]).passed


def test_devise_scores_shape():
    m = DeViSE(192, 16, 6, seed=0)
    assert m.scores(np.zeros((3, 192)), np.eye(6)[:4]).shape == (3, 4)
