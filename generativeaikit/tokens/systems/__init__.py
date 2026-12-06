"""Models and algorithms for :mod:`generativeaikit.tokens`."""

from generativeaikit.tokens.systems.analogy import *  # noqa: F403
from generativeaikit.tokens.systems.analogy import __all__ as _analogy
from generativeaikit.tokens.systems.bpe import *  # noqa: F403
from generativeaikit.tokens.systems.bpe import __all__ as _bpe
from generativeaikit.tokens.systems.byte_ngram import *  # noqa: F403
from generativeaikit.tokens.systems.byte_ngram import __all__ as _byte_ngram
from generativeaikit.tokens.systems.bytes import *  # noqa: F403
from generativeaikit.tokens.systems.bytes import __all__ as _bytes
from generativeaikit.tokens.systems.compression import *  # noqa: F403
from generativeaikit.tokens.systems.compression import __all__ as _compression
from generativeaikit.tokens.systems.cw import *  # noqa: F403
from generativeaikit.tokens.systems.cw import __all__ as _cw
from generativeaikit.tokens.systems.debias import *  # noqa: F403
from generativeaikit.tokens.systems.debias import __all__ as _debias
from generativeaikit.tokens.systems.distributional import *  # noqa: F403
from generativeaikit.tokens.systems.distributional import __all__ as _distributional
from generativeaikit.tokens.systems.fasttext import *  # noqa: F403
from generativeaikit.tokens.systems.fasttext import __all__ as _fasttext
from generativeaikit.tokens.systems.glitch import *  # noqa: F403
from generativeaikit.tokens.systems.glitch import __all__ as _glitch
from generativeaikit.tokens.systems.glove import *  # noqa: F403
from generativeaikit.tokens.systems.glove import __all__ as _glove
from generativeaikit.tokens.systems.lsa import *  # noqa: F403
from generativeaikit.tokens.systems.lsa import __all__ as _lsa
from generativeaikit.tokens.systems.sentencepiece import *  # noqa: F403
from generativeaikit.tokens.systems.sentencepiece import __all__ as _sentencepiece
from generativeaikit.tokens.systems.unigram import *  # noqa: F403
from generativeaikit.tokens.systems.unigram import __all__ as _unigram
from generativeaikit.tokens.systems.word2vec import *  # noqa: F403
from generativeaikit.tokens.systems.word2vec import __all__ as _word2vec
from generativeaikit.tokens.systems.wordpiece import *  # noqa: F403
from generativeaikit.tokens.systems.wordpiece import __all__ as _wordpiece

__all__: list[str] = [
    *_analogy,
    *_bpe,
    *_byte_ngram,
    *_bytes,
    *_compression,
    *_cw,
    *_debias,
    *_distributional,
    *_fasttext,
    *_glitch,
    *_glove,
    *_lsa,
    *_sentencepiece,
    *_unigram,
    *_word2vec,
    *_wordpiece,
]
