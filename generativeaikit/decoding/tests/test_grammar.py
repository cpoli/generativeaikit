"""Regex to DFA compilation, token indexing and grammar-constrained generation."""

import itertools
import re

import numpy as np
import pytest

from generativeaikit import datasets
from generativeaikit.decoding import (
    arithmetic_regex,
    compile_regex,
    generate,
    grammar_processor,
    random_markov_lm,
    token_index,
)

PATTERNS = [
    ("", "ab"),
    ("a(b|c)*d", "abcd"),
    ("\\d+", "0123456789a"),
    ("a.b", "abc"),
    ("[a-c]x?", "abcdx"),
    ("[^a]+", "abc"),
    ("[ab-]{2}", "ab-c"),
    ("[]a]b", "]ab"),
    ("[\\]b]", "]ab"),
    ("a{1,3}b{2,}", "ab"),
    ("(ab|ba){0,2}", "ab"),
    ("\\+a*", "+a"),
]


@pytest.mark.parametrize(("pattern", "alphabet"), PATTERNS)
def test_compiled_fsm_agrees_with_re_on_every_short_string(pattern, alphabet):
    fsm = compile_regex(pattern, alphabet)
    for n in range(6 if len(alphabet) < 6 else 4):
        for chars in itertools.product(alphabet, repeat=n):
            s = "".join(chars)
            assert fsm.accepts(s) == (re.fullmatch(pattern, s) is not None), s


def test_walk_off_the_alphabet_or_after_a_dead_state():
    fsm = compile_regex("ab", "abc")
    assert fsm.walk("z") == -1 and not fsm.accepts("az")
    assert fsm.walk("cb") == -1


@pytest.mark.parametrize(
    ("pattern", "message"),
    [
        ("a(", "unclosed '\\('"),
        ("a)", "unbalanced"),
        ("x", "not in the alphabet"),
        ("a{2", "unclosed '{'"),
        ("a{x}", "bad repetition"),
        ("a{3,1}", "bad repetition"),
        ("a{-1}", "bad repetition"),
        ("*a", "nothing to repeat"),
        ("[b-a]", "bad range"),
        ("a\\", "unexpected end"),
        ("[^ab]", "matches nothing"),
    ],
)
def test_bad_patterns(pattern, message):
    with pytest.raises(ValueError, match=message):
        compile_regex(pattern, "ab")


@pytest.mark.parametrize("alphabet", ["", "aa"])
def test_bad_alphabet(alphabet):
    with pytest.raises(ValueError, match="alphabet"):
        compile_regex("a", alphabet)


def test_token_index_removes_tokens_that_strand_the_decoder():
    fsm = compile_regex("ab+", "ab")
    idx = token_index(fsm, ["a", "b", "bb", "ba", "ab"])
    assert idx.allowed(0).tolist() == [True, False, False, False, True]
    after_a = idx.next_state[0, 0]
    assert idx.allowed(after_a).tolist() == [False, True, True, False, False]
    assert idx.walk(np.array([0, 1, 2])) >= 0
    assert idx.walk(np.array([1, 0])) == -1  # disallowed, then anything
    with pytest.raises(ValueError, match="non-empty"):
        token_index(fsm, ["a", ""])


def test_dataset_problems_are_in_the_arithmetic_language():
    fsm = compile_regex(arithmetic_regex(2), datasets.ARITHMETIC_CHARS)
    for op in "+*":
        data = datasets.arithmetic(50, 2, op=op, seed=1)
        for p, a in zip(data.problems, data.answers, strict=True):
            assert fsm.accepts(p + a[:-1])
    assert not fsm.accepts("1+2") and not fsm.accepts("123+4=5")


def test_every_constrained_generation_parses():
    tokens = [*datasets.ARITHMETIC_CHARS, "12", "+1", "=9"]
    eos = tokens.index(".")
    idx = token_index(compile_regex(arithmetic_regex(2), datasets.ARITHMETIC_CHARS), tokens)
    lm = random_markov_lm(len(tokens), seed=0)
    rng = np.random.default_rng(0)
    for _ in range(40):
        g = generate(lm, np.array([1]), 12, rng, processors=[grammar_processor(idx, eos)], eos=eos)
        text = "1" + "".join(tokens[t] for t in g.tokens)
        assert text.endswith(".")
        assert re.fullmatch(arithmetic_regex(2), text[:-1])
        problem, answer = text.split("=")
        assert datasets.verify(answer, problem + "=") in (True, False)


def test_grammar_processor_rejects_a_prompt_outside_the_grammar():
    idx = token_index(compile_regex("ab", "ab"), ["a", "b"])
    proc = grammar_processor(idx)
    with pytest.raises(ValueError, match="left the grammar"):
        proc(np.array([1]), np.array([], dtype=np.int64), np.zeros(2))
    out = proc(np.array([0]), np.array([], dtype=np.int64), np.zeros(2))
    assert out.tolist() == [-np.inf, 0.0]
