import numpy as np
import pytest

from generativeaikit.datasets import (
    COLOURS,
    SHAPES,
    DigitImages,
    ShapeImages,
    caption,
    digits,
    shapes,
)


@pytest.mark.parametrize("size", [8, 16])
def test_shapes_images_match_their_attributes(size):
    s = shapes(400, size=size, seed=0)
    assert isinstance(s, ShapeImages)
    assert s.images.shape == (400, size, size, 3)
    assert s.images.min() >= 0 and s.images.max() <= 1
    for i in range(400):
        img = s.images[i]
        on = img.max(-1) > 0
        assert on.any()
        # one colour per image, taken from the palette
        colour = img[on][0]
        assert np.allclose(img[on], colour)
        assert np.allclose(colour, s.palette[s.colour[i]])
        r, c = np.nonzero(on)
        # the centre of the shape's bounding box is in the stated quadrant
        assert ((r.min() + r.max()) / 2 < size / 2) == (s.row[i] < size / 2)
        assert ((c.min() + c.max()) / 2 < size / 2) == (s.col[i] < size / 2)
    assert set(s.shape.tolist()) == set(range(len(SHAPES)))
    assert set(s.colour.tolist()) == set(range(len(COLOURS)))
    assert set(s.size.tolist()) == {0, 1}


def test_shape_kinds_have_distinct_footprints():
    s = shapes(400, size=16, seed=1)
    big = s.size == 1
    area = s.images.max(-1).astype(bool).sum((1, 2))
    by_kind = {k: set(area[(s.shape == k) & big].tolist()) for k in range(len(SHAPES))}
    assert all(len(v) == 1 for v in by_kind.values())  # translation-invariant footprints
    assert len({v.pop() for v in by_kind.values()}) == len(SHAPES)
    square, circle = SHAPES.index("square"), SHAPES.index("circle")
    i = np.flatnonzero((s.shape == square) & big)[0]
    j = np.flatnonzero((s.shape == circle) & big)[0]
    assert area[i] > area[j]


def test_captions_follow_the_grammar():
    s = shapes(50, size=8, seed=2)
    for i in range(50):
        attrs = s.attributes(i)
        assert s.captions[i] == caption(attrs)
        words = s.captions[i].split()
        assert words[0] == "a" and words[3] in SHAPES
        assert words[1] in ("small", "large") and words[2] in COLOURS
        assert words[4:6] == ["in", "the"] and words[6] in ("top", "bottom")
        assert words[7] in ("left", "right")
    assert caption(dict(shape="bar", colour="red", size="large", position="top left")) == (
        "a large red bar in the top left"
    )


def test_caption_rejects_unknown_attributes():
    with pytest.raises(ValueError, match="shape"):
        caption(dict(shape="face", colour="red", size="large", position="top left"))
    with pytest.raises(KeyError):
        caption(dict(shape="bar"))


def test_shapes_are_seeded_and_reject_bad_sizes():
    assert np.array_equal(shapes(5, seed=3).images, shapes(5, seed=3).images)
    assert not np.array_equal(shapes(5, seed=3).images, shapes(5, seed=4).images)
    with pytest.raises(ValueError, match="size"):
        shapes(5, size=12, seed=0)


SEGMENTS = {  # standard seven-segment encodings, segments a..g
    0: "abcdef",
    1: "bc",
    2: "abdeg",
    3: "abcdg",
    4: "bcfg",
    5: "acdfg",
    6: "acdefg",
    7: "abc",
    8: "abcdefg",
    9: "abcdfg",
}


@pytest.mark.parametrize("size", [8, 16])
def test_digits_render_seven_segment_glyphs(size):
    d = digits(300, size=size, seed=0)
    assert isinstance(d, DigitImages)
    assert d.images.shape == (300, size, size)
    assert set(d.labels.tolist()) == set(range(10))
    f = size // 8
    for img, label, (r, c) in zip(d.images, d.labels, d.offset, strict=True):
        glyph = img[r : r + 7 * f, c : c + 4 * f][::f, ::f] > 0
        assert img.sum() == img[r : r + 7 * f, c : c + 4 * f].sum()
        # middle of each segment, in the 7x4 base glyph
        probes = dict(a=(0, 1), b=(1, 3), c=(5, 3), d=(6, 1), e=(5, 0), f=(1, 0), g=(3, 1))
        lit = {seg for seg, (i, j) in probes.items() if glyph[i, j]}
        assert lit == set(SEGMENTS[int(label)])


def test_identical_digits_differ_only_by_translation():
    d = digits(200, size=16, seed=1)
    ones = d.images[d.labels == 8]
    assert len({int(img.sum()) for img in ones}) == 1
    assert len({img.tobytes() for img in ones}) > 1


def test_digits_reject_bad_size():
    with pytest.raises(ValueError, match="size"):
        digits(3, size=10, seed=0)
