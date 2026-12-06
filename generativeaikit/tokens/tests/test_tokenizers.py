"""Tests for the tokenizers: Gage compression, BPE, byte BPE, WordPiece, unigram, bytes."""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from generativeaikit import tokens
from generativeaikit.tokens.core.base import Tokenizer, round_trips
from generativeaikit.tokens.systems.unigram import _logsumexp
from generativeaikit.tokens.utils.text import META, pretokenize, split_meta

CORPUS = "the cat sat on the mat. the dog sat on the log!\nthe end " * 6


@pytest.fixture(scope="module")
def trained() -> dict[str, Tokenizer]:
    return {
        "bpe": tokens.train_bpe(CORPUS, 30),
        "byte_bpe": tokens.train_byte_bpe(CORPUS, 30),
        "wordpiece": tokens.train_wordpiece(CORPUS, 40),
        "unigram": tokens.train_unigram(CORPUS, 30),
        "sp_unigram": tokens.train_sentencepiece(CORPUS, 30),
        "sp_bpe": tokens.train_sentencepiece(CORPUS, 30, model="bpe"),
        "bytes": tokens.ByteTokenizer(),
    }


# ---------------------------------------------------------------- protocol


def test_every_tokenizer_satisfies_protocol_and_round_trips(trained: dict[str, Tokenizer]) -> None:
    for name, tok in trained.items():
        assert isinstance(tok, Tokenizer), name
        assert round_trips(tok, "the cat sat on the log. the end"), name


ALPHABET = st.text(alphabet="the catsmondlg.!\n", max_size=40)


@settings(max_examples=30, deadline=None)
@given(text=ALPHABET)
def test_round_trip_property(trained: dict[str, Tokenizer], text: str) -> None:
    for name, tok in trained.items():
        if name == "wordpiece":
            continue  # a character never seen word-initially is [UNK] (BERT's rule)
        assert round_trips(tok, text), (name, text)


@settings(max_examples=30, deadline=None)
@given(text=st.text(max_size=20))
def test_byte_tokenizers_round_trip_any_unicode(trained: dict[str, Tokenizer], text: str) -> None:
    assert round_trips(trained["bytes"], text)
    assert round_trips(trained["byte_bpe"], text)


def test_round_trips_rejects_out_of_range_ids() -> None:
    class Bad:
        vocab_size = 1

        def encode(self, text: str) -> list[int]:
            return [5]

        def decode(self, ids: object) -> str:
            return ""

    assert not round_trips(Bad(), "x")


# ---------------------------------------------------------------- Gage 1994


def test_gage_round_trip_and_table_invariant() -> None:
    data = b"to be or not to be, that is the question " * 4
    c = tokens.bpe_compress(data)
    assert tokens.bpe_decompress(c) == data
    assert c.original_length == len(data)
    # Each code is absent from the original data: a true free byte.
    assert all(code not in data for code, _, _ in c.table)
    assert len(c.data) < len(data)
    assert c.ratio == (len(c.data) + 3 * len(c.table)) / len(data)


def test_gage_closed_form_abab() -> None:
    c = tokens.bpe_compress(b"ABABABAB")
    # AB -> X (4 times), XX -> Y (2 times), YY -> Z (1 time < 2, stop).
    assert len(c.table) == 2 and len(c.data) == 2


def test_gage_stopping_branches() -> None:
    assert tokens.bpe_compress(b"").table == ()  # no pair at all
    assert tokens.bpe_compress(b"abc", min_count=2).table == ()  # best pair seen once
    assert tokens.bpe_compress(b"abab" * 4, max_rounds=1).table[0][1:] == (97, 98)
    every_byte = bytes(range(256)) * 2
    c = tokens.bpe_compress(every_byte)  # no free byte
    assert c.table == () and c.data == every_byte
    assert tokens.Compressed(b"", (), 0).ratio == 0.0
    with pytest.raises(ValueError):
        tokens.bpe_compress(b"ab", min_count=1)


# ---------------------------------------------------------------- BPE


def test_sennrich_toy_first_merges() -> None:
    # The worked example of Sennrich et al. (2016), Figure 1.
    text = "low " * 5 + "lower " * 2 + "newest " * 6 + "widest " * 3
    tok = tokens.train_bpe(text, 3)
    # es (9), est</w> (9), then lo (7); "low" and "low</w>" stay separate symbols.
    assert [tok.vocab[tok.n_base + r] for r in range(3)] == ["es", "est</w>", "lo"]


def test_bpe_unknown_character_maps_to_unk() -> None:
    tok = tokens.train_bpe("aaa bbb", 2)
    assert tok.encode("z")[0] == 0
    assert tok.tokens("z") == [tokens.UNK]


def test_bpe_final_char_never_seen_finally_decodes() -> None:
    tok = tokens.train_bpe("ab", 0)
    # "b" was only seen word-finally and "a" only initially: "ba" uses plain "a".
    assert tok.decode(tok.encode("ba")) == "ba"


def test_bpe_without_end_of_word_marker() -> None:
    tok = tokens.train_bpe("low lower " * 5, 5, end_of_word="")
    assert round_trips(tok, "low lower")


def test_bpe_dropout_limits() -> None:
    tok = tokens.train_bpe(CORPUS, 30)
    rng = np.random.default_rng(0)
    text = "the cat sat"
    assert tok.encode(text, dropout=0.0) == tok.encode(text)
    # p = 1 skips every merge: only base symbols remain.
    assert all(i < tok.n_base for i in tok.encode(text, dropout=1.0, rng=rng))
    many = {tuple(tok.encode(text, dropout=0.5, rng=rng)) for _ in range(30)}
    assert len(many) > 1
    assert all(tok.decode(list(s)) == text for s in many)
    with pytest.raises(ValueError):
        tok.encode(text, dropout=0.1)


def test_bpe_cache_returns_identical_ids() -> None:
    tok = tokens.train_bpe(CORPUS, 10)
    assert tok.encode("the the") == tok.encode("the") + tok.encode(" ") + tok.encode("the")


def test_byte_bpe_token_bytes_and_dropout() -> None:
    tok = tokens.train_byte_bpe(CORPUS, 30)
    assert tok.vocab_size == 256 + len(tok.merges)
    assert b"".join(tok.token_bytes(i) for i in tok.encode(" the cat")) == b" the cat"
    rng = np.random.default_rng(1)
    assert tok.encode(" the", dropout=1.0, rng=rng) == list(b" the")
    assert tok.encode("\xff") == list("\xff".encode())  # never an unknown token
    with pytest.raises(ValueError):
        tok.encode("x", dropout=0.5)


# ---------------------------------------------------------------- WordPiece


def test_wordpiece_greedy_and_unk() -> None:
    tok = tokens.train_wordpiece("unhappy unhappily happy happily " * 5, 30)
    assert tok.vocab[0] == tokens.UNK_PIECE
    assert tok.tokens("zzz") == [tokens.UNK_PIECE]
    ids = tok.encode("happily unhappy")
    assert tok.decode(ids) == "happily unhappy"  # the space chunk is a piece
    pieces = tok.tokens("unhappily")
    assert all(p.startswith(tokens.CONTINUATION) for p in pieces[1:])
    assert "".join(p.removeprefix(tokens.CONTINUATION) for p in pieces) == "unhappily"


def test_wordpiece_likelihood_score_prefers_rare_parts() -> None:
    # Score c(ab)/(c(a)c(b)): "x"+"##y" (3/9) beats the frequent "a"+"##b" (15/450),
    # where count-based BPE would merge "ab" first.
    tok = tokens.train_wordpiece("xy " * 3 + "ab ab ab ac ad ae " * 5, 20)
    merged = [p for p in tok.vocab[1:] if len(p.removeprefix(tokens.CONTINUATION)) > 1]
    assert merged[0] == "xy"
    bpe = tokens.train_bpe("xy " * 3 + "ab ab ab ac ad ae " * 5, 1, end_of_word="")
    assert bpe.vocab[-1] == "ab"


def test_wordpiece_vocab_size_reached_or_pairs_exhausted() -> None:
    small = tokens.train_wordpiece("ab ab", 1000)
    assert "ab" in small.vocab  # ran out of pairs before the target
    assert small.vocab_size < 1000


# ---------------------------------------------------------------- unigram


def _toy_unigram() -> tokens.UnigramTokenizer:
    p = np.array([1e-6, 0.2, 0.2, 0.15, 0.25, 0.2])
    return tokens.UnigramTokenizer(("<unk>", "a", "b", "ab", "ba", "aba"), np.log(p))


def _segmentations(tok: tokens.UnigramTokenizer, word: str) -> list[tuple[int, ...]]:
    out = []
    for cuts in itertools.product([0, 1], repeat=len(word) - 1):
        pieces, start = [], 0
        for k, cut in enumerate([*cuts, 1], start=1):
            if cut:
                pieces.append(word[start:k])
                start = k
        if all(p in tok.pieces[1:] for p in pieces):
            out.append(tuple(tok.pieces.index(p) for p in pieces))
    return out


def test_unigram_viterbi_matches_brute_force() -> None:
    tok = _toy_unigram()
    segs = _segmentations(tok, "abab")
    best = max(segs, key=lambda s: sum(tok.log_probs[i] for i in s))
    assert tuple(tok.segment("abab")) == best


def test_unigram_forward_equals_sum_over_segmentations() -> None:
    tok = _toy_unigram()
    for alpha in (1.0, 0.5):
        segs = _segmentations(tok, "ababa")
        brute = math.log(sum(math.exp(alpha * sum(tok.log_probs[i] for i in s)) for s in segs))
        assert abs(tok.log_marginal("ababa", alpha) - brute) < 1e-10


def test_unigram_sampler_matches_p_alpha() -> None:
    tok = _toy_unigram()
    segs = _segmentations(tok, "aba")
    alpha = 0.5
    w = np.array([math.exp(alpha * sum(tok.log_probs[i] for i in s)) for s in segs])
    expected = w / w.sum()
    rng = np.random.default_rng(0)
    n = 4000
    draws = [tuple(tok.sample("aba", alpha, rng)) for _ in range(n)]
    freq = np.array([draws.count(s) / n for s in segs])
    assert np.abs(freq - expected).max() < 0.03


def test_unigram_expected_counts_sum_to_expected_length() -> None:
    tok = _toy_unigram()
    counts, logz = tok._expected_counts("ab")
    # Segmentations: (a, b) with weight .04 and (ab,) with weight .15.
    assert abs(logz - math.log(0.04 + 0.15)) < 1e-10
    assert abs(sum(counts.values()) - (2 * 0.04 + 0.15) / 0.19) < 1e-10


def test_unigram_unknown_character_and_encode_modes() -> None:
    tok = _toy_unigram()
    assert tok.segment("z") == [0]
    rng = np.random.default_rng(0)
    assert tok.decode(tok.encode("abba", alpha=1.0, rng=rng)) == "abba"
    assert tok.decode(tok.encode("ab ba")) == "ab<unk>ba"  # no piece covers the space
    assert tok.tokens("aba") == ["aba"]
    with pytest.raises(ValueError):
        tok.encode("ab", alpha=0.5)


def test_logsumexp_all_minus_inf() -> None:
    assert _logsumexp([-math.inf, -math.inf]) == -math.inf


def test_train_unigram_prunes_and_validates() -> None:
    tok = tokens.train_unigram("the then there these those " * 20, 12)
    assert all(c in tok.pieces for c in set("thenrso"))  # characters always kept
    assert tok.vocab_size <= 12 + 1 + len(set("thenrso "))
    with pytest.raises(ValueError):
        tokens.train_unigram("ab", 5, shrink=1.0)


# ---------------------------------------------------------------- SentencePiece


def test_sentencepiece_meta_space_and_bad_model() -> None:
    uni = tokens.train_sentencepiece("to be or not to be " * 20, 20)
    assert isinstance(uni, tokens.UnigramTokenizer)
    assert any(p.startswith(META) for p in uni.pieces)
    assert uni.decode(uni.encode(" to  be ")) == " to  be "
    bpe = tokens.train_sentencepiece("to be " * 5, 1, model="bpe")
    assert isinstance(bpe, tokens.BPETokenizer) and bpe.merges == ()
    with pytest.raises(ValueError):
        tokens.train_sentencepiece("x", 5, model="wordpiece")


def test_pretokenizers() -> None:
    assert split_meta("a b") == ["a", META + "b"]
    assert "".join(pretokenize("I'll  go", "bytelevel")) == "I'll  go"
    with pytest.raises(ValueError):
        pretokenize("x", "nope")


# ---------------------------------------------------------------- bytes


def test_byte_tokenizer_specials_and_utf8() -> None:
    tok = tokens.ByteTokenizer()
    assert tok.vocab_size == 259
    assert tok.encode("é") == [0xC3 + 3, 0xA9 + 3]
    assert tok.decode([tok.pad, tok.eos, *tok.encode("hi")]) == "hi"
    assert tok.decode([0xC3 + 3]) == "�"  # truncated UTF-8


def test_bytes_per_token_and_changed_tokens() -> None:
    tok = tokens.ByteTokenizer()
    assert tokens.bytes_per_token(tok, "") == 0.0
    assert tokens.bytes_per_token(tok, "é") == 1.0
    bpe = tokens.train_byte_bpe(CORPUS, 30)
    assert tokens.bytes_per_token(bpe, "the cat sat on the mat") > 1.0
    assert tokens.changed_tokens(tok, "abc", "abc") == 0
    assert tokens.changed_tokens(tok, "abc", "abXc") == 1
    assert tokens.changed_tokens(tok, "aaaa", "aa") == 2
