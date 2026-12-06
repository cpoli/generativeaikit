import numpy as np
import pytest

from generativeaikit import neural
from generativeaikit.tools import MemN2N, memn2n_accuracy, story_task, train_memn2n


def test_story_answers_follow_the_supporting_sentences():
    for hops in (1, 2):
        t = story_task(50, hops=hops, seed=2)
        moved = t.vocab.index("moved")
        for s, q, a, sup in zip(t.stories, t.questions, t.answers, t.supporting, strict=False):
            last = s[sup[0]]
            assert last[1] == moved and last[2] == a
            subject = q[2] if hops == 1 else s[sup[1]][0]
            assert last[0] == subject
            later = [r for r in s[sup[0] + 1 :] if r[0] == subject and r[1] == moved]
            assert not later  # it really is the person's last move
            if hops == 2:
                assert s[sup[1]][2] == q[2] and s[sup[1]][1] == t.vocab.index("got")


def test_story_validation():
    with pytest.raises(ValueError, match="hops"):
        story_task(1, hops=3)
    with pytest.raises(ValueError):
        story_task(1, hops=2, n_sentences=2)


def test_memn2n_gradcheck():
    t = story_task(3, hops=2, n_sentences=4, seed=0)
    m = MemN2N(len(t.vocab), 4, dim=4, hops=2)

    def fn(w0, w2):
        m.E[0].weight, m.E[2].weight = w0, w2
        return neural.cross_entropy(m(t.stories, t.questions), t.answers)

    assert neural.gradcheck(fn, [m.E[0].weight, m.E[2].weight]).passed


def test_one_hop_solves_task_one_and_attends_to_the_fact():
    train, test = story_task(500, seed=0), story_task(200, seed=1)
    m = train_memn2n(train, hops=1, steps=200)
    assert memn2n_accuracy(m, test) > 0.95
    att = m.attention(test.stories, test.questions)
    assert att.shape == (1, 200, 6) and np.allclose(att.sum(-1), 1)
    assert (att[0].argmax(-1) == test.supporting[:, 0]).mean() > 0.9


def test_two_supporting_facts_need_two_hops():
    # Sukhbaatar et al. 2015, Table 1: task 2 fails with one hop, is solved with more.
    train, test = story_task(1000, hops=2, seed=0), story_task(200, hops=2, seed=1)
    one = memn2n_accuracy(train_memn2n(train, hops=1, steps=200), test)
    two_model = train_memn2n(train, hops=2, steps=200)
    two = memn2n_accuracy(two_model, test)
    assert one < 0.7 < 0.95 < two
    att = two_model.attention(test.stories, test.questions)
    assert (att[0].argmax(-1) == test.supporting[:, 1]).mean() > 0.9  # hop 1: who got it
    assert (att[1].argmax(-1) == test.supporting[:, 0]).mean() > 0.9  # hop 2: where they went
