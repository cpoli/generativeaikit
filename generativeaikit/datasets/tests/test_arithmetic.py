import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from generativeaikit.datasets import (
    ARITHMETIC_CHARS,
    ArithmeticProblems,
    ModularAddition,
    arithmetic,
    modular_addition,
    verify,
)

# --- modular addition -------------------------------------------------------------------


def test_modular_addition_covers_all_pairs_once():
    m = modular_addition(7, train_fraction=0.4, seed=0)
    assert isinstance(m, ModularAddition)
    assert m.tokens.shape == (49, 3)
    assert (m.tokens[:, 2] == 7).all()  # the "=" token
    assert len({(a, b) for a, b, _ in m.tokens.tolist()}) == 49
    assert np.array_equal(m.targets, (m.tokens[:, 0] + m.tokens[:, 1]) % 7)
    assert m.vocab_size == 8


def test_modular_addition_split_partitions_the_pairs():
    m = modular_addition(11, train_fraction=0.3, seed=1)
    both = np.concatenate([m.train, m.val])
    assert np.array_equal(np.sort(both), np.arange(121))
    assert len(m.train) == round(0.3 * 121)
    assert not np.array_equal(m.train, modular_addition(11, 0.3, seed=2).train)


@pytest.mark.parametrize(("p", "frac"), [(1, 0.5), (5, 1.5)])
def test_modular_addition_rejects_bad_arguments(p, frac):
    with pytest.raises(ValueError):
        modular_addition(p, frac, seed=0)


# --- multi-digit arithmetic -------------------------------------------------------------


@pytest.mark.parametrize("op", ["+", "*"])
@pytest.mark.parametrize("scratchpad", [False, True])
def test_arithmetic_strings_are_correct_and_verified(op, scratchpad):
    a = arithmetic(200, digits=4, op=op, scratchpad=scratchpad, seed=0)
    assert isinstance(a, ArithmeticProblems)
    assert (a.a < 10_000).all() and (a.b < 10_000).all()
    expected = a.a + a.b if op == "+" else a.a * a.b
    assert np.array_equal(a.c, expected)
    for prob, ans, x, y, z in zip(a.problems, a.answers, a.a, a.b, a.c, strict=True):
        assert prob == f"{x}{op}{y}="
        assert ans.endswith(f"{z}.")
        assert ("[" in ans) == scratchpad
        assert verify(ans, prob)
        assert not verify(f"{z + 1}", prob)


def test_addition_scratchpad_lists_columns_with_carries():
    a = arithmetic(1, digits=3, op="+", scratchpad=True, seed=0)
    x, y = int(a.a[0]), int(a.b[0])
    steps = a.answers[0][1 : a.answers[0].index("]")].split(",")
    carry = 0
    for i, step in enumerate(steps):
        dx, dy = (x // 10**i) % 10, (y // 10**i) % 10
        assert step == f"{dx}+{dy}+{carry}={dx + dy + carry}"
        carry = (dx + dy + carry) // 10
    assert len(steps) == max(len(str(x)), len(str(y)))


def test_multiplication_scratchpad_lists_shifted_partial_products():
    a = arithmetic(1, digits=3, op="*", scratchpad=True, seed=4)
    x, y = int(a.a[0]), int(a.b[0])
    steps = a.answers[0][1 : a.answers[0].index("]")].split(",")
    assert steps == [
        f"{x}*{(y // 10**i) % 10 * 10**i}={x * ((y // 10**i) % 10) * 10**i}"
        for i in range(len(str(y)))
    ]


def test_arithmetic_tokens_encode_problem_and_answer():
    a = arithmetic(50, digits=3, op="+", scratchpad=True, seed=2)
    for row, m, prob, ans in zip(a.tokens, a.mask, a.problems, a.answers, strict=True):
        text = "".join(ARITHMETIC_CHARS[t] for t in row)
        full = prob + ans
        assert text.startswith(full)
        assert set(text[len(full) :]) <= {"."}
        assert m.sum() == len(ans)
        assert m[len(prob) : len(full)].all()
    assert a.vocab == tuple(ARITHMETIC_CHARS)


def test_arithmetic_rejects_bad_arguments():
    with pytest.raises(ValueError, match="op"):
        arithmetic(2, 3, op="-", seed=0)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        arithmetic(2, 10, seed=0)


# --- verify -----------------------------------------------------------------------------


@given(st.integers(0, 10**6), st.integers(0, 10**6), st.sampled_from("+*"))
def test_verify_accepts_exactly_the_true_result(x, y, op):
    z = x + y if op == "+" else x * y
    prob = f"{x}{op}{y}="
    assert verify(str(z), prob)
    assert verify(f" [junk,1+2=3]{z}.\n", prob)
    assert not verify(str(z + 1), prob)


@pytest.mark.parametrize("answer", ["", "abc", "12a", "[1+1=2", "-3", "1.5", "]"])
def test_verify_rejects_malformed_answers(answer):
    assert verify(answer, "1+1=") is False


@pytest.mark.parametrize("problem", ["1-1=", "+1=", "a+b=", "12"])
def test_verify_rejects_malformed_problems(problem):
    with pytest.raises(ValueError, match="problem"):
        verify("0", problem)
