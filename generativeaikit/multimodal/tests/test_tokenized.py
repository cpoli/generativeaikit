import numpy as np
import pytest

from generativeaikit.multimodal.systems.pairs import CAPTION_WORDS, image_text
from generativeaikit.multimodal.systems.tokenized import (
    ORDERS,
    MixedModal,
    fit_image_tokenizer,
    train_mixed_modal,
)


@pytest.fixture(scope="module")
def setup():
    d = image_text(64, seed=0)
    vq = fit_image_tokenizer(d, codebook_size=8, hidden=16, steps=20)
    return d, MixedModal(vq, d_model=8, n_layers=1, n_heads=1, seed=0)


def test_vocabulary_ranges_are_disjoint(setup):
    d, mm = setup
    V = len(CAPTION_WORDS)
    assert (mm.img, mm.end_img, mm.vocab) == (V + 8, V + 9, V + 10)
    assert set(mm.text_ids).isdisjoint(mm.image_ids)
    assert mm.image_ids.min() == V and mm.image_ids.max() == V + 7
    codes = mm.image_tokens(d.images)
    assert codes.shape == (64, 4) and ((codes >= V) & (codes < V + 8)).all()


def test_both_orders_hold_the_same_tokens(setup):
    d, mm = setup
    a, b = (mm.sequences(d, o) for o in ORDERS)
    assert a.shape == b.shape == (64, mm.length)
    assert (np.sort(a, axis=1) == np.sort(b, axis=1)).all()
    assert (a[:, 9] == mm.img).all() and (a[:, 14] == mm.end_img).all()
    assert (b[:, 1] == mm.img).all() and (b[:, 6] == mm.end_img).all()
    assert (a[:, 1:9] == d.tokens[:, 1:9]).all() and (b[:, 7:15] == d.tokens[:, 1:9]).all()
    with pytest.raises(ValueError, match="order"):
        mm.sequences(d, "audio")


def test_untrained_loss_is_near_uniform_and_training_lowers_it(setup):
    d, mm = setup
    seq = mm.sequences(d, "text-image")
    first = mm.lm.loss(seq[:, :-1], seq[:, 1:]).item()
    assert abs(first - np.log(mm.vocab)) < 0.3  # small init: close to log V
    r = train_mixed_modal(mm, d, steps=40, lr=1e-2)
    assert r.losses[-5:].mean() < 0.7 * r.losses[:5].mean()
    with pytest.raises(ValueError):
        train_mixed_modal(mm, d, steps=0)


def test_masks_keep_each_modality_in_its_range(setup):
    d, mm = setup
    images = mm.generate(d.tokens[:3], temperature=1.0, seed=1)
    assert images.shape == (3, 8, 8, 3) and images.min() >= 0 and images.max() <= 1
    for text in mm.caption(d.images[:3]):
        assert len(text.split()) == 8
        assert all(w in CAPTION_WORDS[3:] for w in text.split())
