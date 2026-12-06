import numpy as np
import pytest

from generativeaikit import neural as nn
from generativeaikit.multimodal import (
    BLIP2,
    CaptionBridge,
    Flamingo,
    LLaVA,
    ViT,
    attribute_loss,
    caption_lm,
    image_text,
    keywords,
    patches,
    text_only_captions,
    train_bridge,
    train_vit,
    vit_scores,
)
from generativeaikit.multimodal.utils.lm import freeze, greedy, lm_forward, trainable


@pytest.fixture(scope="module")
def data():
    return image_text(64, seed=0)


def small_vit(**kw):
    return ViT(d_model=8, n_layers=1, **kw)


def small_lm():
    return nn.TinyGPT(22, 8, 1, 2, 16, seed=1)


def test_patches_layout_and_errors():
    x = np.arange(2 * 4 * 4 * 1, dtype=float).reshape(2, 4, 4, 1)
    p = patches(x, 2)
    assert p.shape == (2, 4, 4)
    assert np.allclose(p[0, 1], [2, 3, 6, 7])  # top-right patch, row-major
    with pytest.raises(ValueError, match="divide"):
        patches(x, 3)
    with pytest.raises(ValueError, match="divide"):
        ViT(image_size=8, patch=3)


def test_vit_without_positions_ignores_patch_order(data):
    m = small_vit(positions=False)
    img = data.images[:3]
    tiles = img.reshape(3, 2, 4, 2, 4, 3)
    swapped = tiles[:, ::-1, :, ::-1].reshape(3, 8, 8, 3)  # patches permuted, kept intact
    with nn.no_grad():
        a, b = m(img).data, m(swapped).data
        c = small_vit(positions=True)
        assert not np.allclose(c(img).data, c(swapped).data)
    assert np.allclose(a, b)


def test_vit_learns_attributes(data):
    m = small_vit()
    before = vit_scores(m, data)
    r = train_vit(m, data, steps=60, batch=32, lr=1e-2)
    after = vit_scores(m, data)
    assert r.losses[-1] < r.losses[0]
    assert after.colour > max(before.colour, 0.5)
    loss = attribute_loss(nn.Tensor(np.zeros((2, 16))), data, np.arange(2))
    assert abs(loss.item() - np.log(4 * 6 * 2 * 4)) < 1e-10


def test_lm_forward_matches_tinygpt_and_hooks(data):
    lm = small_lm()
    ids = data.tokens[:3, :-1]
    with nn.no_grad():
        assert np.allclose(lm_forward(lm, ids).data, lm(ids).data)
        same = lm_forward(lm, ids, before_block=lambda i, x: x).data
        moved = lm_forward(lm, ids, before_block=lambda i, x: x * 2.0).data
    assert np.allclose(same, lm(ids).data) and not np.allclose(moved, same)
    with pytest.raises(ValueError, match="context"):
        lm_forward(lm, np.zeros((1, 17), dtype=np.int64))
    untied = nn.TinyGPT(22, 8, 1, 2, 16, positions="sinusoidal", tie_weights=False)
    with nn.no_grad():
        assert np.allclose(lm_forward(untied, ids).data, untied(ids).data)


def test_prefix_gradient_through_frozen_lm(data):
    lm = freeze(small_lm())
    assert trainable(lm) == []
    ids = data.tokens[:2, :5]
    p = nn.Tensor(np.random.default_rng(0).normal(size=(2, 3, 8)), requires_grad=True)
    r = nn.gradcheck(lambda q: nn.cross_entropy(lm_forward(lm, ids, q), ids), [p])
    assert r.passed


def test_greedy_appends_argmax():
    def logits(ids):
        out = np.zeros((ids.shape[0], ids.shape[1], 5))
        out[:, :, (ids.shape[1] % 5)] = 1.0
        return nn.Tensor(out)

    assert greedy(logits, np.zeros((1, 1), dtype=np.int64), 3).tolist() == [[0, 1, 2, 3]]


def test_keywords_are_a_shuffle_of_the_content_words(data):
    k = keywords(data.tokens)
    assert np.array_equal(np.sort(k, axis=1), np.sort(data.tokens[:, [2, 3, 4, 7, 8]], axis=1))


def test_flamingo_is_the_frozen_lm_at_init(data):
    lm = small_lm()
    m = Flamingo(small_vit(), lm)
    ids = data.tokens[:4, :-1]
    with nn.no_grad():
        assert np.allclose(m(data.images[:4], ids).data, lm(ids).data)
    assert len(m.gates[0].attn.weights) == 4
    assert np.allclose(m.gates[0].attn.weights.sum(axis=-1), 1.0)


def test_base_bridge_is_the_lm(data):
    lm = small_lm()
    m = CaptionBridge(small_vit(), lm)
    with nn.no_grad():
        assert np.allclose(
            m(data.images[:2], data.tokens[:2, :3]).data, lm(data.tokens[:2, :3]).data
        )


@pytest.mark.parametrize("cls", [LLaVA, BLIP2, Flamingo])
def test_bridge_trains_only_the_bridge(data, cls):
    vit, lm = small_vit(), small_lm()
    m = cls(vit, lm)
    frozen = [p.data.copy() for p in [*vit.parameters(), *lm.parameters()]]
    bridge = [p.data.copy() for p in trainable(m)]
    assert 0 < len(bridge) < len(m.parameters())
    r = train_bridge(m, data, steps=80, batch=16, lr=3e-2)
    assert all(
        np.array_equal(a, p.data)
        for a, p in zip(frozen, [*vit.parameters(), *lm.parameters()], strict=True)
    )
    assert any(not np.array_equal(a, p.data) for a, p in zip(bridge, trainable(m), strict=True))
    assert r.losses[-10:].mean() < r.losses[:10].mean()
    caps = m.caption(data.images[:2])
    assert len(caps) == 2


def test_blip2_prefix_length_is_the_query_count(data):
    m = BLIP2(small_vit(), small_lm(), n_queries=3)
    assert m.prefix(m.features(data.images[:2])).shape == (2, 3, 8)
    with pytest.raises(ValueError):
        BLIP2(small_vit(), small_lm(), n_queries=0)


def test_caption_lm_and_text_only_captions(data):
    lm = caption_lm(data, d_model=8, steps=30)
    caps = text_only_captions(lm, 3)
    assert len(caps) == 3 and len(set(caps)) == 1  # nothing to condition on
