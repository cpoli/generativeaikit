generativeaikit.multimodal
==========================

.. include:: /_generated/nav/multimodal.rst

.. automodule:: generativeaikit.multimodal
   :no-members:

Every public name in ``core.base`` and ``systems`` is re-exported as
``generativeaikit.multimodal.<name>``; for example ``generativeaikit.multimodal.image_text`` is
:func:`generativeaikit.multimodal.systems.pairs.image_text`, the captioned shape images that every
image example shares. Generated captions are scored attribute by attribute into an
:class:`~generativeaikit.multimodal.core.base.AttributeScores`. Plots live in
:mod:`generativeaikit.multimodal.visualizers.plots`, which ``import generativeaikit`` does not load. The
history behind each module is in :doc:`/history/multimodal_breakthroughs`.

Core types
----------

.. automodule:: generativeaikit.multimodal.core.base
   :members:

Image-caption pairs and scoring
-------------------------------

.. automodule:: generativeaikit.multimodal.systems.pairs
   :members:

Annotation as translation
-------------------------

.. automodule:: generativeaikit.multimodal.systems.translation
   :members:

Joint embeddings: DeViSE, CLIP and SigLIP
-----------------------------------------

.. automodule:: generativeaikit.multimodal.systems.contrastive
   :members:

Captioning
----------

.. automodule:: generativeaikit.multimodal.systems.captioning
   :members:

WaveNet
-------

.. automodule:: generativeaikit.multimodal.systems.wavenet
   :members:

PixelCNN
--------

.. automodule:: generativeaikit.multimodal.systems.pixelcnn
   :members:

Text-to-image GAN
-----------------

.. automodule:: generativeaikit.multimodal.systems.gan_cls
   :members:

FiLM
----

.. automodule:: generativeaikit.multimodal.systems.film
   :members:

Vision transformer
------------------

.. automodule:: generativeaikit.multimodal.systems.vit
   :members:

Images as tokens: DALL·E and Chameleon
--------------------------------------

.. automodule:: generativeaikit.multimodal.systems.tokenized
   :members:

Residual vector quantization
----------------------------

.. automodule:: generativeaikit.multimodal.systems.rvq
   :members:

Bridges: Flamingo, BLIP-2 and LLaVA
-----------------------------------

.. automodule:: generativeaikit.multimodal.systems.bridges
   :members:

Canonical correlation analysis
------------------------------

.. automodule:: generativeaikit.multimodal.systems.cca
   :members:

Connectionist temporal classification
-------------------------------------

.. automodule:: generativeaikit.multimodal.systems.ctc
   :members:

Visual question answering
-------------------------

.. automodule:: generativeaikit.multimodal.systems.vqa
   :members:

wav2vec 2.0
-----------

.. automodule:: generativeaikit.multimodal.systems.wav2vec
   :members:

Perceiver
---------

.. automodule:: generativeaikit.multimodal.systems.perceiver
   :members:

Modality gap
------------

.. automodule:: generativeaikit.multimodal.systems.modality_gap
   :members:

Object hallucination
--------------------

.. automodule:: generativeaikit.multimodal.systems.hallucination
   :members:

Utilities: k-means
------------------

.. automodule:: generativeaikit.multimodal.utils.cluster
   :members:

Utilities: frozen language models
---------------------------------

.. automodule:: generativeaikit.multimodal.utils.lm
   :members:

Visualizers
-----------

.. automodule:: generativeaikit.multimodal.visualizers.plots
   :members:
