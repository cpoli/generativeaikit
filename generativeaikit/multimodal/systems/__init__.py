"""Models and algorithms for :mod:`generativeaikit.multimodal`."""

from generativeaikit.multimodal.systems.bridges import *  # noqa: F403
from generativeaikit.multimodal.systems.bridges import __all__ as _bridges
from generativeaikit.multimodal.systems.captioning import *  # noqa: F403
from generativeaikit.multimodal.systems.captioning import __all__ as _captioning
from generativeaikit.multimodal.systems.cca import *  # noqa: F403
from generativeaikit.multimodal.systems.cca import __all__ as _cca
from generativeaikit.multimodal.systems.contrastive import *  # noqa: F403
from generativeaikit.multimodal.systems.contrastive import __all__ as _contrastive
from generativeaikit.multimodal.systems.ctc import *  # noqa: F403
from generativeaikit.multimodal.systems.ctc import __all__ as _ctc
from generativeaikit.multimodal.systems.film import *  # noqa: F403
from generativeaikit.multimodal.systems.film import __all__ as _film
from generativeaikit.multimodal.systems.gan_cls import *  # noqa: F403
from generativeaikit.multimodal.systems.gan_cls import __all__ as _gan_cls
from generativeaikit.multimodal.systems.hallucination import *  # noqa: F403
from generativeaikit.multimodal.systems.hallucination import __all__ as _hallucination
from generativeaikit.multimodal.systems.modality_gap import *  # noqa: F403
from generativeaikit.multimodal.systems.modality_gap import __all__ as _modality_gap
from generativeaikit.multimodal.systems.pairs import *  # noqa: F403
from generativeaikit.multimodal.systems.pairs import __all__ as _pairs
from generativeaikit.multimodal.systems.perceiver import *  # noqa: F403
from generativeaikit.multimodal.systems.perceiver import __all__ as _perceiver
from generativeaikit.multimodal.systems.pixelcnn import *  # noqa: F403
from generativeaikit.multimodal.systems.pixelcnn import __all__ as _pixelcnn
from generativeaikit.multimodal.systems.rvq import *  # noqa: F403
from generativeaikit.multimodal.systems.rvq import __all__ as _rvq
from generativeaikit.multimodal.systems.tokenized import *  # noqa: F403
from generativeaikit.multimodal.systems.tokenized import __all__ as _tokenized
from generativeaikit.multimodal.systems.translation import *  # noqa: F403
from generativeaikit.multimodal.systems.translation import __all__ as _translation
from generativeaikit.multimodal.systems.vit import *  # noqa: F403
from generativeaikit.multimodal.systems.vit import __all__ as _vit
from generativeaikit.multimodal.systems.vqa import *  # noqa: F403
from generativeaikit.multimodal.systems.vqa import __all__ as _vqa
from generativeaikit.multimodal.systems.wav2vec import *  # noqa: F403
from generativeaikit.multimodal.systems.wav2vec import __all__ as _wav2vec
from generativeaikit.multimodal.systems.wavenet import *  # noqa: F403
from generativeaikit.multimodal.systems.wavenet import __all__ as _wavenet

__all__: list[str] = [
    *_bridges,
    *_captioning,
    *_cca,
    *_contrastive,
    *_ctc,
    *_film,
    *_gan_cls,
    *_hallucination,
    *_modality_gap,
    *_pairs,
    *_perceiver,
    *_pixelcnn,
    *_rvq,
    *_tokenized,
    *_translation,
    *_vit,
    *_vqa,
    *_wav2vec,
    *_wavenet,
]
