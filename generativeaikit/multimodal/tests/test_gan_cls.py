import numpy as np
import pytest

from generativeaikit import neural as nn
from generativeaikit.multimodal.systems.gan_cls import (
    TextGAN,
    gan_cls_loss,
    image_attributes,
    train_text_gan,
)
from generativeaikit.multimodal.systems.pairs import image_text


def _bce(logit, target):
    p = 1 / (1 + np.exp(-logit))
    return -(target * np.log(p) + (1 - target) * np.log(1 - p)).mean()


def test_gan_cls_loss_closed_form():
    r, w, f = np.array([1.0, -0.5]), np.array([0.3, 2.0]), np.array([-1.0, 0.7])
    want = _bce(r, 1) + 0.5 * _bce(w, 0) + 0.5 * _bce(f, 0)
    got = gan_cls_loss(nn.Tensor(r), nn.Tensor(w), nn.Tensor(f)).item()
    assert abs(got - want) < 1e-10


def test_image_attributes_reads_real_images_and_blank():
    d = image_text(100, seed=0)
    colour, position = image_attributes(d.images, d)
    assert np.all(colour == d.colour)
    assert (position == d.position).mean() > 0.9
    c, p = image_attributes(np.zeros((1, 8, 8, 3)), d)
    assert c[0] == -1 and p[0] == -1


def test_parameter_halves_partition():
    m = TextGAN(hidden=8)
    g, dpar = m.generator_parameters(), m.discriminator_parameters()
    assert len(g) + len(dpar) == len(m.parameters())
    assert not {id(p) for p in g} & {id(p) for p in dpar}


def _pair_accuracy(matching):
    d = image_text(200, seed=0)
    m = TextGAN(hidden=16, seed=0)
    losses = train_text_gan(m, d, steps=80, batch=16, lr=5e-3, matching_aware=matching)
    assert losses.shape == (80, 2) and np.all(np.isfinite(losses))
    wrong = np.roll(d.tokens, 1, axis=0)
    with nn.no_grad():
        right = m.score(nn.Tensor(d.pixels), d.tokens).data
        mismatched = m.score(nn.Tensor(d.pixels), wrong).data
    return (right > mismatched).mean(), m


def test_matching_aware_discriminator_judges_the_pairing():
    aware, m = _pair_accuracy(True)
    plain, _ = _pair_accuracy(False)
    assert aware > 0.75 and aware > plain + 0.1
    assert m.generate(image_text(2, seed=1).tokens).shape == (2, 8, 8, 3)
    with pytest.raises(ValueError):
        train_text_gan(m, image_text(4, seed=0), steps=0)
