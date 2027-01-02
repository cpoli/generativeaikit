"""Losses, networks and training procedures of :mod:`generativeaikit.adversarial`."""

from generativeaikit.adversarial.systems.augmentation import *  # noqa: F403
from generativeaikit.adversarial.systems.augmentation import __all__ as _augmentation
from generativeaikit.adversarial.systems.bigan import *  # noqa: F403
from generativeaikit.adversarial.systems.bigan import __all__ as _bigan
from generativeaikit.adversarial.systems.divergences import *  # noqa: F403
from generativeaikit.adversarial.systems.divergences import __all__ as _divergences
from generativeaikit.adversarial.systems.domain import *  # noqa: F403
from generativeaikit.adversarial.systems.domain import __all__ as _domain
from generativeaikit.adversarial.systems.feature_matching import *  # noqa: F403
from generativeaikit.adversarial.systems.feature_matching import __all__ as _feature_matching
from generativeaikit.adversarial.systems.games import *  # noqa: F403
from generativeaikit.adversarial.systems.games import __all__ as _games
from generativeaikit.adversarial.systems.gan import *  # noqa: F403
from generativeaikit.adversarial.systems.gan import __all__ as _gan
from generativeaikit.adversarial.systems.imitation import *  # noqa: F403
from generativeaikit.adversarial.systems.imitation import __all__ as _imitation
from generativeaikit.adversarial.systems.infogan import *  # noqa: F403
from generativeaikit.adversarial.systems.infogan import __all__ as _infogan
from generativeaikit.adversarial.systems.losses import *  # noqa: F403
from generativeaikit.adversarial.systems.losses import __all__ as _losses
from generativeaikit.adversarial.systems.networks import *  # noqa: F403
from generativeaikit.adversarial.systems.networks import __all__ as _networks
from generativeaikit.adversarial.systems.predictability import *  # noqa: F403
from generativeaikit.adversarial.systems.predictability import __all__ as _predictability
from generativeaikit.adversarial.systems.progressive import *  # noqa: F403
from generativeaikit.adversarial.systems.progressive import __all__ as _progressive
from generativeaikit.adversarial.systems.projection import *  # noqa: F403
from generativeaikit.adversarial.systems.projection import __all__ as _projection
from generativeaikit.adversarial.systems.stylegan import *  # noqa: F403
from generativeaikit.adversarial.systems.stylegan import __all__ as _stylegan
from generativeaikit.adversarial.systems.stylegan2 import *  # noqa: F403
from generativeaikit.adversarial.systems.stylegan2 import __all__ as _stylegan2
from generativeaikit.adversarial.systems.translation import *  # noqa: F403
from generativeaikit.adversarial.systems.translation import __all__ as _translation
from generativeaikit.adversarial.systems.truncation import *  # noqa: F403
from generativeaikit.adversarial.systems.truncation import __all__ as _truncation
from generativeaikit.adversarial.systems.unrolled import *  # noqa: F403
from generativeaikit.adversarial.systems.unrolled import __all__ as _unrolled
from generativeaikit.adversarial.systems.vqgan import *  # noqa: F403
from generativeaikit.adversarial.systems.vqgan import __all__ as _vqgan

__all__ = [
    *_augmentation,
    *_bigan,
    *_divergences,
    *_domain,
    *_feature_matching,
    *_games,
    *_gan,
    *_imitation,
    *_infogan,
    *_losses,
    *_networks,
    *_predictability,
    *_progressive,
    *_projection,
    *_stylegan,
    *_stylegan2,
    *_translation,
    *_truncation,
    *_unrolled,
    *_vqgan,
]
