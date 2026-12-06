"""Models and algorithms for :mod:`llmkit.ngrams`."""

from llmkit.ngrams.systems.brown import *  # noqa: F403
from llmkit.ngrams.systems.brown import __all__ as _brown
from llmkit.ngrams.systems.collocations import *  # noqa: F403
from llmkit.ngrams.systems.collocations import __all__ as _collocations
from llmkit.ngrams.systems.counts import *  # noqa: F403
from llmkit.ngrams.systems.counts import __all__ as _counts
from llmkit.ngrams.systems.entropy import *  # noqa: F403
from llmkit.ngrams.systems.entropy import __all__ as _entropy
from llmkit.ngrams.systems.markov import *  # noqa: F403
from llmkit.ngrams.systems.markov import __all__ as _markov
from llmkit.ngrams.systems.nplm import *  # noqa: F403
from llmkit.ngrams.systems.nplm import __all__ as _nplm
from llmkit.ngrams.systems.perplexity import *  # noqa: F403
from llmkit.ngrams.systems.perplexity import __all__ as _perplexity
from llmkit.ngrams.systems.pitman_yor import *  # noqa: F403
from llmkit.ngrams.systems.pitman_yor import __all__ as _pitman_yor
from llmkit.ngrams.systems.smoothing import *  # noqa: F403
from llmkit.ngrams.systems.smoothing import __all__ as _smoothing
from llmkit.ngrams.systems.suffix_array import *  # noqa: F403
from llmkit.ngrams.systems.suffix_array import __all__ as _suffix_array
from llmkit.ngrams.systems.zipf import *  # noqa: F403
from llmkit.ngrams.systems.zipf import __all__ as _zipf

__all__: list[str] = [
    *_counts,
    *_perplexity,
    *_smoothing,
    *_markov,
    *_zipf,
    *_entropy,
    *_collocations,
    *_suffix_array,
    *_brown,
    *_nplm,
    *_pitman_yor,
]
