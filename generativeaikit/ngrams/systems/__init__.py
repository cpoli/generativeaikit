"""Models and algorithms for :mod:`generativeaikit.ngrams`."""

from generativeaikit.ngrams.systems.brown import *  # noqa: F403
from generativeaikit.ngrams.systems.brown import __all__ as _brown
from generativeaikit.ngrams.systems.cache import *  # noqa: F403
from generativeaikit.ngrams.systems.cache import __all__ as _cache
from generativeaikit.ngrams.systems.collocations import *  # noqa: F403
from generativeaikit.ngrams.systems.collocations import __all__ as _collocations
from generativeaikit.ngrams.systems.counts import *  # noqa: F403
from generativeaikit.ngrams.systems.counts import __all__ as _counts
from generativeaikit.ngrams.systems.entropy import *  # noqa: F403
from generativeaikit.ngrams.systems.entropy import __all__ as _entropy
from generativeaikit.ngrams.systems.markov import *  # noqa: F403
from generativeaikit.ngrams.systems.markov import __all__ as _markov
from generativeaikit.ngrams.systems.maxent import *  # noqa: F403
from generativeaikit.ngrams.systems.maxent import __all__ as _maxent
from generativeaikit.ngrams.systems.noisy_channel import *  # noqa: F403
from generativeaikit.ngrams.systems.noisy_channel import __all__ as _noisy_channel
from generativeaikit.ngrams.systems.nplm import *  # noqa: F403
from generativeaikit.ngrams.systems.nplm import __all__ as _nplm
from generativeaikit.ngrams.systems.perplexity import *  # noqa: F403
from generativeaikit.ngrams.systems.perplexity import __all__ as _perplexity
from generativeaikit.ngrams.systems.pitman_yor import *  # noqa: F403
from generativeaikit.ngrams.systems.pitman_yor import __all__ as _pitman_yor
from generativeaikit.ngrams.systems.ppm import *  # noqa: F403
from generativeaikit.ngrams.systems.ppm import __all__ as _ppm
from generativeaikit.ngrams.systems.smoothing import *  # noqa: F403
from generativeaikit.ngrams.systems.smoothing import __all__ as _smoothing
from generativeaikit.ngrams.systems.suffix_array import *  # noqa: F403
from generativeaikit.ngrams.systems.suffix_array import __all__ as _suffix_array
from generativeaikit.ngrams.systems.zipf import *  # noqa: F403
from generativeaikit.ngrams.systems.zipf import __all__ as _zipf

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
    *_ppm,
    *_noisy_channel,
    *_maxent,
    *_cache,
]
