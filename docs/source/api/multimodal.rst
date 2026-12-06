llmkit.multimodal
=================

.. include:: /_generated/nav/multimodal.rst

.. automodule:: llmkit.multimodal
   :no-members:

Every public name in ``core.base`` and ``systems`` is re-exported as
``llmkit.multimodal.<name>``; for example ``llmkit.multimodal.image_text`` is
:func:`llmkit.multimodal.systems.pairs.image_text`, the captioned shape images that every
image example shares. Generated captions are scored attribute by attribute into an
:class:`~llmkit.multimodal.core.base.AttributeScores`. Plots live in
:mod:`llmkit.multimodal.visualizers.plots`, which ``import llmkit`` does not load. The
history behind each module is in :doc:`/history/multimodal_breakthroughs`.

Core types
----------

.. automodule:: llmkit.multimodal.core.base
   :members:

Image-caption pairs and scoring
-------------------------------

.. automodule:: llmkit.multimodal.systems.pairs
   :members:

Annotation as translation
-------------------------

.. automodule:: llmkit.multimodal.systems.translation
   :members:

Joint embeddings: DeViSE, CLIP and SigLIP
-----------------------------------------

.. automodule:: llmkit.multimodal.systems.contrastive
   :members:

Captioning
----------

.. automodule:: llmkit.multimodal.systems.captioning
   :members:

WaveNet
-------

.. automodule:: llmkit.multimodal.systems.wavenet
   :members:

PixelCNN
--------

.. automodule:: llmkit.multimodal.systems.pixelcnn
   :members:

Text-to-image GAN
-----------------

.. automodule:: llmkit.multimodal.systems.gan_cls
   :members:

FiLM
----

.. automodule:: llmkit.multimodal.systems.film
   :members:

Vision transformer
------------------

.. automodule:: llmkit.multimodal.systems.vit
   :members:

Images as tokens: DALL·E and Chameleon
--------------------------------------

.. automodule:: llmkit.multimodal.systems.tokenized
   :members:

Residual vector quantization
----------------------------

.. automodule:: llmkit.multimodal.systems.rvq
   :members:

Bridges: Flamingo, BLIP-2 and LLaVA
-----------------------------------

.. automodule:: llmkit.multimodal.systems.bridges
   :members:

Utilities: k-means
------------------

.. automodule:: llmkit.multimodal.utils.cluster
   :members:

Utilities: frozen language models
---------------------------------

.. automodule:: llmkit.multimodal.utils.lm
   :members:

Visualizers
-----------

.. automodule:: llmkit.multimodal.visualizers.plots
   :members:
