"""Models and algorithms for :mod:`llmkit.multimodal`."""

from llmkit.multimodal.systems.bridges import *  # noqa: F403
from llmkit.multimodal.systems.bridges import __all__ as _bridges
from llmkit.multimodal.systems.captioning import *  # noqa: F403
from llmkit.multimodal.systems.captioning import __all__ as _captioning
from llmkit.multimodal.systems.contrastive import *  # noqa: F403
from llmkit.multimodal.systems.contrastive import __all__ as _contrastive
from llmkit.multimodal.systems.film import *  # noqa: F403
from llmkit.multimodal.systems.film import __all__ as _film
from llmkit.multimodal.systems.gan_cls import *  # noqa: F403
from llmkit.multimodal.systems.gan_cls import __all__ as _gan_cls
from llmkit.multimodal.systems.pairs import *  # noqa: F403
from llmkit.multimodal.systems.pairs import __all__ as _pairs
from llmkit.multimodal.systems.pixelcnn import *  # noqa: F403
from llmkit.multimodal.systems.pixelcnn import __all__ as _pixelcnn
from llmkit.multimodal.systems.rvq import *  # noqa: F403
from llmkit.multimodal.systems.rvq import __all__ as _rvq
from llmkit.multimodal.systems.tokenized import *  # noqa: F403
from llmkit.multimodal.systems.tokenized import __all__ as _tokenized
from llmkit.multimodal.systems.translation import *  # noqa: F403
from llmkit.multimodal.systems.translation import __all__ as _translation
from llmkit.multimodal.systems.vit import *  # noqa: F403
from llmkit.multimodal.systems.vit import __all__ as _vit
from llmkit.multimodal.systems.wavenet import *  # noqa: F403
from llmkit.multimodal.systems.wavenet import __all__ as _wavenet

__all__: list[str] = [
    *_bridges,
    *_captioning,
    *_contrastive,
    *_film,
    *_gan_cls,
    *_pairs,
    *_pixelcnn,
    *_rvq,
    *_tokenized,
    *_translation,
    *_vit,
    *_wavenet,
]
