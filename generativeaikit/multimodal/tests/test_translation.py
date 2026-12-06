import numpy as np
import pytest

from generativeaikit.multimodal import (
    CAPTION_WORDS,
    Blobs,
    annotate,
    content_words,
    ibm_model1,
    image_text,
    segment_blobs,
    word_counts,
)
from generativeaikit.multimodal.utils.cluster import kmeans


@pytest.fixture(scope="module")
def data():
    return image_text(200, seed=0)


def test_kmeans_separates_clusters_and_errors():
    rng = np.random.default_rng(0)
    x = np.concatenate([rng.normal(0, 0.1, (20, 2)), rng.normal(5, 0.1, (20, 2))])
    c, lab = kmeans(x, 2)
    assert len(set(lab[:20])) == 1 and len(set(lab[20:])) == 1 and lab[0] != lab[-1]
    with pytest.raises(ValueError, match="exceeds"):
        kmeans(x, 41)
    same, lab = kmeans(np.zeros((3, 1)), 2)  # all distances zero: uniform seeding
    assert np.allclose(same, 0) and lab.tolist() == [0, 0, 0]


def test_blob_bags_include_null_and_foreground_only(data):
    b = segment_blobs(data.images, k=6)
    assert isinstance(b, Blobs) and b.centres.shape == (6, 4)
    empty = data.images.reshape(200, 4, 2, 4, 2, 3).max(axis=(2, 4, 5)).reshape(200, 16) == 0
    assert np.array_equal(b.ids == -1, empty)
    assert np.all(b.bags[:, -1] == 1) and np.all(b.bags[:, :-1].sum(axis=1) >= 1)


def test_word_counts_are_three_content_words(data):
    c = word_counts(data)
    assert np.all(c.sum(axis=1) == 3)
    assert c[0, CAPTION_WORDS.index(data.captions[0].split()[2])] == 1


def test_em_is_monotone_and_rows_are_distributions(data):
    b = segment_blobs(data.images, k=8)
    lex = ibm_model1(b.bags, word_counts(data), iterations=15)
    assert np.all(np.diff(lex.log_likelihood) >= -1e-9)
    assert np.allclose(lex.table.sum(axis=1), 1.0)
    assert (annotate(lex, b.bags, "colour") == data.colour).mean() > 0.8


def test_em_recovers_a_one_to_one_lexicon():
    bags = np.array([[1, 0, 0, 1], [0, 1, 0, 1], [0, 0, 1, 1], [1, 1, 0, 1]], dtype=float)
    words = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0]], dtype=float)
    lex = ibm_model1(bags, words, iterations=60)
    assert np.allclose(lex.table[:3], np.eye(3), atol=1e-2)


def test_content_words_and_errors():
    assert len(content_words("colour")) == 6 and len(content_words("shape")) == 4
    with pytest.raises(ValueError, match="kind"):
        content_words("position")
