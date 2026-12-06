"""SentencePiece (Kudo and Richardson, 2018): tokenization straight from raw text.

Earlier subword tokenizers ran on text a language-specific pre-tokenizer had
already split into words, and threw the spaces away; ``decode`` then had to
guess where they went. SentencePiece treats the input as one stream of
characters, makes the space visible as ``"▁"`` (U+2581) and lets it be part
of a piece, so decoding is exact concatenation:

.. math::

   \\operatorname{decode}(\\operatorname{encode}(s)) = s.

Either BPE or the unigram LM can learn the pieces; only the handling of
whitespace changes.
"""

from __future__ import annotations

from llmkit.tokens.systems.bpe import BPETokenizer, train_bpe
from llmkit.tokens.systems.unigram import UnigramTokenizer, train_unigram
from llmkit.tokens.utils.text import pretokenize

__all__ = ["train_sentencepiece"]


def train_sentencepiece(
    text: str, vocab_size: int, model: str = "unigram"
) -> UnigramTokenizer | BPETokenizer:
    """Train a SentencePiece-style tokenizer with the ``"meta"`` pre-tokenizer.

    Parameters
    ----------
    text
        Raw training text; nothing is normalised or discarded.
    vocab_size
        Target vocabulary size, the special ``<unk>`` included. Single
        characters are always kept, so the result may be larger.
    model
        ``"unigram"`` (the default of the SentencePiece library) or ``"bpe"``.

    Returns
    -------
    llmkit.tokens.systems.unigram.UnigramTokenizer or llmkit.tokens.systems.bpe.BPETokenizer
        A tokenizer whose pieces carry ``"▁"`` for the spaces they include.

    Raises
    ------
    ValueError
        ``model`` is neither ``"unigram"`` nor ``"bpe"``.

    References
    ----------
    T. Kudo and J. Richardson, "SentencePiece: a simple and language
    independent subword tokenizer and detokenizer for neural text
    processing", *EMNLP* 2018 (system demonstrations), 66-71.

    Examples
    --------
    >>> tok = train_sentencepiece("to be or not to be " * 20, 18, model="bpe")
    >>> tok.tokens("to be or not")
    ['to', '▁be', '▁or', '▁not']
    >>> tok.decode(tok.encode("not  to be")) == "not  to be"
    True
    """
    if model == "unigram":
        return train_unigram(text, max(vocab_size - 1, 1), pretokenizer="meta")
    if model == "bpe":
        chunks = pretokenize(text, "meta")
        n_base = len({c for chunk in chunks for c in chunk}) + 1
        return train_bpe(text, max(vocab_size - n_base, 0), pretokenizer="meta", end_of_word="")
    raise ValueError(f"model must be 'unigram' or 'bpe', not {model!r}")
