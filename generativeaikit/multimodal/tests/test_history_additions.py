"""Tests for CCA, CTC, open VQA, wav2vec 2.0, the Perceiver, the modality gap and POPE."""

from itertools import product

import numpy as np
import pytest

from generativeaikit import multimodal as mm
from generativeaikit import neural as nn

RTOL = 1e-6


# -- Canonical correlation analysis ---------------------------------------------------


def test_cca_reproduces_hotellings_reading_and_arithmetic_example():
    r = np.array(
        [
            [1.0, 0.6328, 0.2412, 0.0586],
            [0.6328, 1.0, -0.0553, 0.0655],
            [0.2412, -0.0553, 1.0, 0.4248],
            [0.0586, 0.0655, 0.4248, 1.0],
        ]
    )
    result = mm.cca_from_covariance(r[:2, :2], r[:2, 2:], r[2:, 2:])
    np.testing.assert_allclose(result.correlations, [0.3945, 0.0688], atol=1e-4)


def test_cca_projections_have_unit_variance_and_the_stated_correlations():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(200, 4))
    y = x[:, :3] @ rng.normal(size=(3, 3)) + rng.normal(size=(200, 3))
    result = mm.cca(x, y, 2)
    a, b = result.project_x(x), result.project_y(y)
    np.testing.assert_allclose(np.cov(a.T, bias=True), np.eye(2), rtol=RTOL, atol=1e-10)
    cross = (a - a.mean(0)).T @ (b - b.mean(0)) / 200
    np.testing.assert_allclose(cross, np.diag(result.correlations), rtol=RTOL, atol=1e-10)


def test_a_ridge_lowers_the_reported_correlation():
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=(2, 20, 5))
    assert mm.cca(x, y, 1, reg=1.0).correlations[0] < mm.cca(x, y, 1).correlations[0]


def test_cca_retrieves_the_right_captions():
    data = mm.image_text(1500, seed=0)
    test = mm.image_text(100, seed=1)
    counts = mm.caption_counts(data)
    np.testing.assert_allclose(counts.sum(axis=1), counts[0].sum(), rtol=RTOL)
    result = mm.cca(data.pixels, counts, 8, reg=0.01)
    assert mm.cca_retrieval(result, test.pixels, mm.caption_counts(test)) > 0.5


def test_cca_validation():
    eye = np.eye(2)
    with pytest.raises(ValueError, match="k must be at most"):
        mm.cca_from_covariance(eye, eye, eye, 3)
    with pytest.raises(ValueError, match="reg must not be negative"):
        mm.cca_from_covariance(eye, eye, eye, reg=-1.0)
    with pytest.raises(ValueError, match="same number of rows"):
        mm.cca(np.ones((3, 2)), np.ones((4, 2)))


# -- Connectionist temporal classification --------------------------------------------


def _path_probabilities(logits):
    """Probability of every path through one utterance, by enumeration."""
    p = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    T, K = p.shape
    return {path: np.prod(p[np.arange(T), path]) for path in product(range(K), repeat=T)}


def test_ctc_loss_and_posterior_match_the_sum_over_all_paths():
    logits = np.random.default_rng(0).normal(size=(2, 5, 3))
    labels = np.array([[1, 1, 0], [2, 1, 2]])
    total, posterior = [], np.zeros_like(logits)
    for i in range(2):
        target = labels[i][labels[i] > 0].tolist()
        paths = {
            path: q
            for path, q in _path_probabilities(logits[i]).items()
            if mm.collapse(np.array(path)).tolist() == target
        }
        total.append(sum(paths.values()))
        for path, q in paths.items():
            posterior[i, np.arange(5), path] += q / total[-1]
    loss = mm.ctc_loss(nn.Tensor(logits), labels)
    np.testing.assert_allclose(loss.data, -np.mean(np.log(total)), rtol=RTOL)
    np.testing.assert_allclose(mm.ctc_posterior(logits, labels), posterior, rtol=RTOL, atol=1e-12)


def test_ctc_loss_passes_gradcheck():
    logits = np.random.default_rng(1).normal(size=(2, 6, 4))
    labels = np.array([[1, 1, 3], [2, 0, 0]])
    assert nn.gradcheck(lambda t: mm.ctc_loss(t, labels), [nn.Tensor(logits, True)]).passed


@pytest.mark.parametrize(
    ("labels", "message"),
    [
        ([[1]], "same number of rows"),
        ([[1, 0], [0, 0]], "at least one symbol a row"),
        ([[1, 0], [0, 1]], "at least one symbol a row"),
        ([[1, 0], [3, 0]], "below the 3 classes"),
        ([[1, 2], [1, 1]], "does not fit in 2 frames"),
    ],
)
def test_ctc_label_validation(labels, message):
    with pytest.raises(ValueError, match=message):
        mm.ctc_loss(nn.Tensor(np.zeros((2, 2, 3))), np.array(labels))


def test_tone_speech_alignment_agrees_with_the_transcript():
    data = mm.tone_speech(20, seed=0)
    assert data.features.shape == (20, 40, 24)
    for path, row in zip(data.alignment, data.labels, strict=True):
        spoken = row[row > 0]
        merged = spoken[np.r_[True, spoken[1:] != spoken[:-1]]]
        read = mm.collapse(path)
        assert read[np.r_[True, read[1:] != read[:-1]]].tolist() == merged.tolist()
    with pytest.raises(ValueError, match="at most 6"):
        mm.tone_speech(2, n_symbols=7)


def test_ctc_learns_to_transcribe_without_timing():
    data, test = mm.tone_speech(300, seed=0), mm.tone_speech(60, seed=1)
    model = mm.CTCNet(seed=0)
    before = mm.label_error_rate(mm.transcribe(model, test.features), test.labels)
    mm.train_ctc(model, data, steps=200, seed=0)
    after = mm.label_error_rate(mm.transcribe(model, test.features), test.labels)
    assert after < 0.15 < before


def test_training_on_an_alignment_lowers_the_loss():
    data = mm.tone_speech(60, seed=0)
    assert mm.uniform_alignment(data.labels, 40).shape == (60, 40)
    model = mm.CTCNet(seed=0)
    first = mm.label_error_rate(mm.transcribe(model, data.features), data.labels)
    mm.train_ctc(model, data, data.alignment, steps=80, seed=0)
    assert mm.label_error_rate(mm.transcribe(model, data.features), data.labels) < first


def test_label_error_rate_counts_edits():
    truth = np.array([[1, 2, 3, 0], [2, 2, 0, 0]])
    read = [np.array([1, 3]), np.array([2, 1, 2])]  # one deletion, one insertion
    np.testing.assert_allclose(mm.label_error_rate(read, truth), 2 / 5, rtol=RTOL)
    with pytest.raises(ValueError, match="same length"):
        mm.label_error_rate(read[:1], truth)


# -- Visual question answering --------------------------------------------------------


def test_questions_have_the_answer_shown_in_the_image():
    data = mm.image_text(300, seed=0)
    q = mm.ask_open_questions(data, 200, bias=0.8, seed=0)
    np.testing.assert_array_equal(q.shape, data.shape[q.index])
    for i in range(20):
        assert mm.ANSWERS[q.answer[i]] in data.captions[q.index[i]]
        assert mm.question_text(q, i).endswith("?")


def test_a_habit_can_be_answered_without_looking():
    data = mm.image_text(1000, seed=0)
    train = mm.ask_open_questions(data, 1500, bias=0.9, seed=0)
    changed = mm.ask_open_questions(data, 500, bias=0.9, shift=1, seed=1)
    blind = mm.VQANet(look=False, seed=0)
    mm.train_open_vqa(blind, data.pixels, train, steps=150, seed=0)
    assert mm.open_vqa_accuracy(blind, data.pixels, train) > 0.85
    assert mm.open_vqa_accuracy(blind, data.pixels, changed) < 0.2
    seeing = mm.VQANet(seed=0)
    mm.train_open_vqa(seeing, data.pixels, train, steps=300, seed=0)
    assert mm.open_vqa_accuracy(seeing, data.pixels, changed) > 0.6


def test_questions_need_an_image_for_every_answer():
    with pytest.raises(ValueError, match="no image for one of the answers"):
        mm.ask_open_questions(mm.image_text(1, seed=0), 50, seed=0)


# -- wav2vec 2.0 ----------------------------------------------------------------------


def test_span_mask_hides_stretches_in_every_row():
    mask = mm.span_mask(50, 30, start=0.0, length=3, seed=0)
    assert mask.shape == (50, 30)
    assert mask.any(axis=1).all()
    assert not mask.all(axis=1).any()


def test_masked_frames_do_not_reach_the_context():
    data = mm.tone_speech(2, seed=0)
    model = mm.Wav2Vec(seed=0)
    latent = model.encode(data.features)
    mask = np.zeros((2, 40), dtype=bool)
    mask[:, 10:13] = True
    changed = latent.data.copy()
    changed[:, 10:13] += 5.0
    a, b = model.context(latent, mask), model.context(nn.Tensor(changed), mask)
    np.testing.assert_allclose(a.data, b.data, rtol=RTOL, atol=1e-12)
    assert not np.allclose(a.data, model.context(latent).data)
    assert model(data.features).shape == (2, 40, 6)


def test_pretraining_beats_the_untrained_network():
    sound = mm.tone_speech(300, noise=0.6, seed=0)
    labelled = mm.tone_speech(30, noise=0.6, seed=20)
    test = mm.tone_speech(60, noise=0.6, seed=1)
    model = mm.Wav2Vec(seed=0)
    untrained = mm.readout_error(model, labelled, test)
    mm.pretrain_wav2vec(model, sound.features, steps=250, seed=0)
    assert mm.readout_error(model, labelled, test) < untrained
    assert 0.0 < mm.readout_error(None, labelled, test) < 1.0


# -- Perceiver ------------------------------------------------------------------------


def test_perceiver_ignores_the_order_of_its_input():
    data = mm.image_text(4, seed=0)
    elements = mm.image_elements(data.images)
    assert elements.shape == (4, 64, 34)
    order = np.random.default_rng(0).permutation(64)
    model = mm.Perceiver(4, seed=0)
    np.testing.assert_allclose(
        model(elements).data, model(elements[:, order]).data, rtol=RTOL, atol=1e-10
    )


def test_perceiver_learns_shapes():
    data = mm.image_text(1000, seed=0)
    x = mm.image_elements(data.images)
    model = mm.Perceiver(4, seed=0)
    mm.train_perceiver(model, x, data.shape, steps=150, seed=0)
    assert mm.perceiver_accuracy(model, x, data.shape) > 0.5


def test_audio_elements_have_the_channels_of_image_elements():
    assert mm.audio_elements(np.zeros((2, 800))).shape[::2] == (2, 34)
    with pytest.raises(ValueError, match="at least 80 samples"):
        mm.audio_elements(np.zeros((2, 79)))


def test_latents_save_attention():
    assert mm.attention_pairs(100, layers=2) == 2 * 100**2
    assert mm.attention_pairs(10_000, 8) < mm.attention_pairs(10_000)


# -- Modality gap ---------------------------------------------------------------------


def test_modality_gap_is_the_distance_between_unit_means():
    x, y = np.array([[3.0, 0.0], [0.0, 2.0]]), np.array([[-1.0, 0.0]])
    np.testing.assert_allclose(mm.modality_gap(x, y), np.hypot(1.5, 0.5), rtol=RTOL)
    np.testing.assert_allclose(mm.cone_cosine(np.array([[1.0, 0], [2, 0]])), 1.0, rtol=RTOL)


def test_shifting_closes_the_gap_and_matching_uses_groups():
    rng = np.random.default_rng(0)
    base = rng.normal(size=(50, 8))
    x, y = base + 2 * np.eye(8)[0], base - 2 * np.eye(8)[0]
    a, b = mm.shift_along_gap(x, y, 1.0)
    assert mm.modality_gap(a, b) < 0.3 * mm.modality_gap(x, y)
    np.testing.assert_allclose(mm.matching_accuracy(x, x, np.arange(50)), 1.0, rtol=RTOL)
    np.testing.assert_allclose(mm.matching_accuracy(x, y, np.zeros(50)), 1.0, rtol=RTOL)


def test_modality_gap_validation():
    with pytest.raises(ValueError, match="zero row"):
        mm.modality_gap(np.zeros((2, 2)), np.ones((2, 2)))
    with pytest.raises(ValueError, match="at least 2 rows"):
        mm.cone_cosine(np.ones((1, 2)))


# -- Object hallucination -------------------------------------------------------------


@pytest.mark.parametrize("strategy", ["random", "popular", "adversarial"])
def test_pope_questions_are_balanced_and_true(strategy):
    scenes = mm.object_scenes(200, seed=0)
    image, item, answer = mm.pope_questions(scenes, strategy, seed=0)
    np.testing.assert_array_equal(scenes.present[image, item], answer.astype(bool))
    np.testing.assert_allclose(answer.mean(), 0.5, rtol=RTOL)


def test_pope_rejects_an_unknown_strategy():
    with pytest.raises(ValueError, match="strategy must be"):
        mm.pope_questions(mm.object_scenes(5), "easy")


def test_companions_appear_together():
    linked = mm.co_occurrence(mm.object_scenes(2000, seed=0).present)
    loose = mm.co_occurrence(mm.object_scenes(2000, together=0.5, seed=0).present)
    assert linked[0, 1] > 0.8
    assert abs(loose[0, 1] - 0.5) < 0.1


def test_poller_learns_which_objects_are_there():
    scenes = mm.object_scenes(1500, seed=0)
    model = mm.ObjectPoller(seed=0)
    mm.train_poller(model, scenes, steps=200, seed=0)
    said = model(scenes.images).data > 0
    assert (said == scenes.present).mean() > 0.85


def test_poll_scores():
    s = mm.poll_scores(np.array([1, 1, 1, 0]), np.array([1, 1, 0, 0]))
    np.testing.assert_allclose(
        [s.accuracy, s.precision, s.recall, s.f1, s.yes_rate, s.hallucination_rate],
        [3 / 4, 2 / 3, 1, 4 / 5, 3 / 4, 1 / 2],
        rtol=RTOL,
    )
    assert np.isnan(mm.poll_scores(np.zeros(2), np.array([1, 0])).precision)
    with pytest.raises(ValueError, match="both answers present"):
        mm.poll_scores(np.ones(2), np.ones(2))
