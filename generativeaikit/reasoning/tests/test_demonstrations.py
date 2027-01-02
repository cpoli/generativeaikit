"""What the demonstrations of a prompt teach (Min et al. 2022)."""

import numpy as np
import pytest

from generativeaikit.reasoning.systems import demonstrations as U


@pytest.fixture
def world():
    return U.demonstration_world(4, 6, seed=0)


def test_world(world):
    assert np.allclose(world.inputs.sum(axis=1), 1.0, rtol=1e-6)
    assert world.inputs.min() >= 0.1 / 6 - 1e-12
    assert set(world.labels[0]) <= {0, 1} and set(world.labels[1]) <= {2, 3}


def test_kinds_change_what_they_say(world):
    def pairs(kind, noise=0.0):
        tokens, answers = world.prompts(4000, 3, kind, np.random.default_rng(1), noise)
        assert np.array_equal(tokens[:, -1], answers) or noise
        return tokens[:, :-2:2], tokens[:, 1:-2:2] - 6, answers - 6

    x, gold, answers = pairs("gold")
    space = answers[:, None] // 2
    assert np.all(gold // 2 == space)
    x_random, y, _ = pairs("random labels")
    assert np.array_equal(x, x_random) and np.all(y // 2 == space)
    assert abs(np.mean(y == gold) - 0.5) < 0.03
    x_uniform, y, _ = pairs("random inputs")
    assert np.all(y // 2 == space)
    assert np.allclose(np.bincount(x_uniform.ravel()) / x.size, 1 / 6, atol=0.02)
    _, y, _ = pairs("wrong label space")
    assert np.all(y // 2 == 1 - space)
    _, noisy, _ = pairs("gold", noise=1.0)
    assert abs(np.mean(noisy == gold) - 0.5) < 0.03
    with pytest.raises(ValueError, match="kind"):
        pairs("silver")


def test_training_on_labels_only_and_the_table(world):
    model = U.train_demonstrations(world, shots=2, steps=60, n_train=500, seed=0)
    table = U.demonstration_table(model, world, shots=(0, 2), n=200)
    assert tuple(table.accuracy) == U.DEMONSTRATION_KINDS
    assert table.settings.tolist() == [0, 2]
    zero_shot = [acc[0] for acc in table.accuracy.values()]
    assert np.allclose(zero_shot, zero_shot[0], rtol=1e-6)  # no demonstrations to differ
    assert table.accuracy["gold"][1] > table.accuracy["wrong label space"][1]
