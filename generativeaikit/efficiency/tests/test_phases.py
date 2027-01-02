"""Tests for the simulation of shared and separate prefill machines."""

from __future__ import annotations

import numpy as np
import pytest

from generativeaikit import efficiency as ef


def trace(arrival: list[int], prompt: list[int], output: list[int]) -> ef.Requests:
    return ef.Requests(np.array(arrival), np.array(prompt), np.array(output))


@pytest.mark.parametrize(("split", "tpot"), [(0, 20.2), (1, 20.2 + 10 / 99)])
def test_request_alone(split: int, tpot: float) -> None:
    r = ef.simulate_phases(trace([5], [1000], [100]), prefill_workers=split)
    assert np.allclose([r.ttft[0], r.tpot[0]], [100.0, tpot], rtol=1e-6)


def test_new_prompt_stalls_decoding_only_when_shared() -> None:
    # The second prompt (100 ms) arrives while the first request decodes its ten later tokens.
    two = trace([0, 30], [100, 1000], [11, 1])
    options = {"decode_time": 20.0, "sequence_time": 0.0, "transfer_time": 0.0}
    shared = ef.simulate_phases(two, workers=1, **options)
    split = ef.simulate_phases(two, workers=2, prefill_workers=1, **options)
    assert np.isclose(shared.tpot[0], (10 * 20 + 100) / 10, rtol=1e-6)
    assert np.isclose(split.tpot[0], 20.0, rtol=1e-6)


def test_single_token_answers_have_no_decoding_time() -> None:
    for split in (0, 1):
        r = ef.simulate_phases(trace([0, 0], [10, 10], [1, 1]), prefill_workers=split)
        assert np.allclose(r.tpot, 0.0, atol=1e-12)


def test_attainment() -> None:
    r = ef.PhaseResult(ttft=np.array([1.0, 2.0, 3.0, 4.0]), tpot=np.array([4.0, 1.0, 1.0, 1.0]))
    assert np.isclose(r.attainment(ttft=3.0, tpot=2.0), 0.5, rtol=1e-6)


def test_invalid_arguments() -> None:
    one = trace([0], [1], [1])
    with pytest.raises(ValueError, match="below workers"):
        ef.simulate_phases(one, workers=2, prefill_workers=2)
    with pytest.raises(ValueError, match="decode_time"):
        ef.simulate_phases(one, decode_time=0.0)
    with pytest.raises(ValueError, match="non-negative"):
        ef.simulate_phases(one, transfer_time=-1.0)
