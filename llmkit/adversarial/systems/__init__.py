"""Losses, networks and training procedures of :mod:`llmkit.adversarial`."""

from llmkit.adversarial.systems.divergences import *  # noqa: F403
from llmkit.adversarial.systems.divergences import __all__ as _divergences
from llmkit.adversarial.systems.feature_matching import *  # noqa: F403
from llmkit.adversarial.systems.feature_matching import __all__ as _feature_matching
from llmkit.adversarial.systems.games import *  # noqa: F403
from llmkit.adversarial.systems.games import __all__ as _games
from llmkit.adversarial.systems.gan import *  # noqa: F403
from llmkit.adversarial.systems.gan import __all__ as _gan
from llmkit.adversarial.systems.losses import *  # noqa: F403
from llmkit.adversarial.systems.losses import __all__ as _losses
from llmkit.adversarial.systems.networks import *  # noqa: F403
from llmkit.adversarial.systems.networks import __all__ as _networks
from llmkit.adversarial.systems.predictability import *  # noqa: F403
from llmkit.adversarial.systems.predictability import __all__ as _predictability
from llmkit.adversarial.systems.progressive import *  # noqa: F403
from llmkit.adversarial.systems.progressive import __all__ as _progressive
from llmkit.adversarial.systems.stylegan import *  # noqa: F403
from llmkit.adversarial.systems.stylegan import __all__ as _stylegan
from llmkit.adversarial.systems.translation import *  # noqa: F403
from llmkit.adversarial.systems.translation import __all__ as _translation
from llmkit.adversarial.systems.truncation import *  # noqa: F403
from llmkit.adversarial.systems.truncation import __all__ as _truncation
from llmkit.adversarial.systems.unrolled import *  # noqa: F403
from llmkit.adversarial.systems.unrolled import __all__ as _unrolled
from llmkit.adversarial.systems.vqgan import *  # noqa: F403
from llmkit.adversarial.systems.vqgan import __all__ as _vqgan

__all__ = [
    *_divergences,
    *_feature_matching,
    *_games,
    *_gan,
    *_losses,
    *_networks,
    *_predictability,
    *_progressive,
    *_stylegan,
    *_translation,
    *_truncation,
    *_unrolled,
    *_vqgan,
]
