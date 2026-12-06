import numpy as np

from generativeaikit.tools import (
    DebateResult,
    InterpolationCurve,
    ReflexionResult,
    Step,
    StoryTask,
    Trajectory,
)


def test_story_decode_skips_padding():
    t = StoryTask(
        np.zeros((1, 1, 3), np.int64),
        np.zeros((1, 3), np.int64),
        np.zeros(1, np.int64),
        np.zeros((1, 1), np.int64),
        ("<pad>", "mary", "kitchen"),
    )
    assert t.decode(np.array([[1, 0], [2, 0]])) == "mary kitchen"


def test_interpolation_best_is_the_minimum():
    c = InterpolationCurve(np.array([0.0, 0.5, 1.0]), np.array([5.0, 3.0, 4.0]))
    assert c.best == (0.5, 3.0)


def test_transcript_omits_empty_thoughts_and_observations():
    tr = Trajectory(
        "q?", (Step("think", "Search[x]", "found"), Step("", "Finish[y]", "")), "y", True
    )
    assert tr.transcript().splitlines() == [
        "Question: q?",
        "Thought 1: think",
        "Action 1: Search[x]",
        "Observation 1: found",
        "Action 2: Finish[y]",
    ]


def test_reflexion_solved_by_is_cumulative():
    r = ReflexionResult(np.array([[False, True, False], [False, False, False]]), ((), ()))
    assert r.solved_by.tolist() == [0.0, 0.5, 0.5]


def test_debate_accuracy_and_majority_vote():
    answers = np.array([[[1, 2], [1, 3], [0, 3]], [[1, 3], [1, 3], [1, 3]]])
    d = DebateResult(answers, np.array([1, 3]))
    assert np.allclose(d.accuracy, [4 / 6, 1.0])
    assert d.majority_accuracy.tolist() == [1.0, 1.0]
    tie = DebateResult(np.array([[[0], [2]]]), np.array([2]))
    assert tie.majority_accuracy.tolist() == [0.0]  # ties go to the lowest answer
