Multimodal models: breakthroughs
================================

.. include:: /_generated/nav/multimodal.rst

.. epigraph::

   "We present a neural network that learns visual concepts from natural language
   supervision."
   -- Radford et al., 2021

A multimodal model has to put two kinds of signal in one place. This page follows the
three ways that has been done. The first is *alignment*: map images and words into one
space, whether by translating image regions into words with EM (Barnard, 2003), by
regressing images onto word vectors (DeViSE) or by training two encoders against each
other on a batch of pairs (CLIP, SigLIP). The second is *conditioning*: one modality
steers a network for the other, as a caption decoder reads image features (Show and
Tell, Show, Attend and Tell), a question rescales a CNN's feature maps (FiLM), or a
caption conditions a generator (Reed's GAN-CLS, conditional PixelCNN). The third is
*tokens*: once images and sounds are sequences of discrete codes (PixelCNN and WaveNet
generate them one value at a time; VQ-VAE and SoundStream's residual quantizer make the
codes), a single transformer can model text and image tokens together (DALL·E,
Chameleon). Between them sit the bridges of 2022-2023 (Flamingo, BLIP-2, LLaVA), which
leave a pretrained vision encoder and language model frozen and train only the
connection, and the vision transformer that most of them use as the encoder.

Every image is a synthetic 8x8 coloured shape from ``generativeaikit.datasets.shapes``, with
a caption of the fixed grammar "a {size} {colour} {shape} in the {position}"; every
sound is a synthetic tone from ``generativeaikit.datasets.tones``. Because the grammar is
fixed, a generated caption is scored attribute by attribute, a generated image is read
back by its colour and position, and four (colour, shape) combinations are held out of
training so that every alignment model is tested on pairs it has never seen. The
models have at most about 30k parameters and train in seconds; what they reproduce is
the mechanism and the comparison each paper made, not its scale.

.. contents:: Timeline
   :local:
   :depth: 1

2003 -- Barnard et al.: matching words and pictures
---------------------------------------------------

Barnard, Duygulu, de Freitas, Forsyth, Blei and Jordan treated image annotation as
machine translation. Each image is segmented into regions, each region is quantized to
one of :math:`k` "blobs", and a lexicon :math:`t(w \mid b)` from blobs to words is
learned with IBM Model 1 by EM, as if an image were a sentence in a visual language:

.. math::

   p(w \mid \text{image}) = \frac{1}{|B| + 1} \sum_{b \in B \cup \{\varnothing\}} t(w \mid b).

*Implementation:* :func:`~generativeaikit.multimodal.systems.translation.segment_blobs` clusters
foreground patches with k-means (fitted on all images, training and test), and
:func:`~generativeaikit.multimodal.systems.translation.ibm_model1` learns the
:class:`~generativeaikit.multimodal.core.base.Lexicon`; the log-likelihood rises at every EM step
and :func:`~generativeaikit.multimodal.systems.translation.annotate` names the colour of nearly every
test image. Patch-level blobs replace the paper's Normalized-Cuts regions.

*References:* K. Barnard, P. Duygulu, D. Forsyth, N. de Freitas, D. M. Blei and M. I.
Jordan, "Matching words and pictures", *Journal of Machine Learning Research* 3,
1107--1135, 2003.

.. minigallery:: ../../examples/multimodal/alignment/plot_01_barnard.py

2013 -- DeViSE: images in the space of word vectors
---------------------------------------------------

Frome et al. trained an image model to predict the word vector :math:`v_y` of its label
instead of a one-hot class, with a hinge rank loss against the other labels' vectors,

.. math::

   L = \sum_{j \ne y} \max\bigl(0,\; m - v_y^\top M f(x) + v_j^\top M f(x)\bigr),

so that an image of a class never seen in training can still land near that class's
word vector: zero-shot classification.

*Implementation:* :class:`~generativeaikit.multimodal.systems.contrastive.DeViSE` and
:func:`~generativeaikit.multimodal.systems.contrastive.devise_loss`. A label's vector is the sum
of fixed random vectors of its colour and shape words
(:func:`~generativeaikit.multimodal.systems.contrastive.label_vectors`), standing in for
word2vec; that is what lets a held-out "red circle" be reached from "red square" and
"blue circle". As in the paper, zero-shot accuracy is measured among the unseen labels.

*References:* A. Frome, G. S. Corrado, J. Shlens, S. Bengio, J. Dean, M. Ranzato and
T. Mikolov, "DeViSE: a deep visual-semantic embedding model", *NeurIPS*, 2013.

.. minigallery:: ../../examples/multimodal/alignment/plot_02_devise.py

2015 -- Show and Tell: an image starts the caption decoder
----------------------------------------------------------

Vinyals et al. fed a CNN's image embedding to an LSTM as its first input and trained
the pair end to end on the caption likelihood,

.. math::

   \log p(S \mid I) = \sum_t \log p(S_t \mid I, S_0, \dots, S_{t-1}),

turning captioning into translation from an image into a sentence.

*Implementation:* :class:`~generativeaikit.multimodal.systems.captioning.ShowAndTell` and
:func:`~generativeaikit.multimodal.systems.captioning.train_captioner`, scored on held-out images
by :func:`~generativeaikit.multimodal.systems.pairs.attribute_scores`. A linear image encoder
stands in for the pretrained CNN and decoding is greedy, not beam search.

*References:* O. Vinyals, A. Toshev, S. Bengio and D. Erhan, "Show and tell: a neural
image caption generator", *CVPR*, 2015.

.. minigallery:: ../../examples/multimodal/captioning/plot_03_show_and_tell.py

2015 -- Show, Attend and Tell: looking while describing
-------------------------------------------------------

Xu et al. kept the CNN's grid of features and let the decoder attend over it at every
word, so each word reads a weighted mix of image locations,

.. math::

   \alpha_{t,i} = \operatorname{softmax}_i\bigl(f_\text{att}(a_i, h_{t-1})\bigr), \qquad
   z_t = \sum_i \alpha_{t,i}\, a_i .

*Implementation:* :class:`~generativeaikit.multimodal.systems.captioning.ShowAttendTell` with
:func:`~generativeaikit.multimodal.systems.captioning.soft_attention` over 2x2 patches. The
example checks where the attention goes (on the shape's patches before the colour word,
far above uniform) rather than claiming a better caption score: on 8x8 images a single
image vector already carries most of what the captions need.

*References:* K. Xu, J. Ba, R. Kiros, K. Cho, A. Courville, R. Salakhutdinov, R. Zemel
and Y. Bengio, "Show, attend and tell: neural image caption generation with visual
attention", *ICML*, 2015.

.. minigallery:: ../../examples/multimodal/captioning/plot_04_show_attend_tell.py

2016 -- WaveNet: raw audio one sample at a time
-----------------------------------------------

van den Oord et al. modelled audio autoregressively with stacks of dilated causal
convolutions, whose receptive field doubles with every layer, over 256 mu-law levels,

.. math::

   p(x) = \prod_t p(x_t \mid x_1, \dots, x_{t-1}), \qquad
   f(x) = \operatorname{sign}(x)\frac{\ln(1 + \mu |x|)}{\ln(1 + \mu)},

and conditioned the stack on a global label such as the speaker.

*Implementation:* :class:`~generativeaikit.multimodal.systems.wavenet.WaveNet`,
:func:`~generativeaikit.multimodal.systems.wavenet.mu_law_encode` and
:func:`~generativeaikit.multimodal.systems.wavenet.receptive_field`, on four tones from
``generativeaikit.datasets.tones`` with 32 levels instead of 256. Started from the same
prompt, each class label generates its own frequency, checked by the FFT peak.

*References:* A. van den Oord, S. Dieleman, H. Zen, K. Simonyan, O. Vinyals, A. Graves,
N. Kalchbrenner, A. Senior and K. Kavukcuoglu, "WaveNet: a generative model for raw
audio", arXiv:1609.03499, 2016.

.. minigallery:: ../../examples/multimodal/audio/plot_05_wavenet.py

2016 -- PixelCNN: images pixel by pixel, conditioned on text
------------------------------------------------------------

van den Oord et al. generated images in raster order with masked convolutions that see
only earlier pixels, and added a conditioning vector :math:`h` to every layer,

.. math::

   p(x \mid h) = \prod_{i=1}^{n^2} p(x_i \mid x_1, \dots, x_{i-1}, h).

*Implementation:* :class:`~generativeaikit.multimodal.systems.pixelcnn.PixelCNN` with type A and
B masks (:func:`~generativeaikit.multimodal.systems.pixelcnn.mask_offsets`) on binary
silhouettes, not colour images, compared with independent pixels
(:func:`~generativeaikit.multimodal.systems.pixelcnn.independent_bits`): the unconditional model
lowers the bits per pixel, the caption-conditioned one lowers them again, and its
samples match their captions. There is no gated activation or two-stack blind-spot fix.

*References:* A. van den Oord, N. Kalchbrenner, O. Vinyals, L. Espeholt, A. Graves and
K. Kavukcuoglu, "Conditional image generation with PixelCNN decoders", *NeurIPS*, 2016.

.. minigallery:: ../../examples/multimodal/generation/plot_06_pixelcnn.py

2016 -- Reed et al.: a GAN that reads the caption
-------------------------------------------------

Reed et al. conditioned both halves of a GAN on a text embedding and made the
discriminator matching-aware: besides real and generated images it sees real images
with the wrong caption, labelled fake,

.. math::

   L_D = -\log D(x, t) - \tfrac12\bigl[\log(1 - D(x, \hat t)) + \log(1 - D(G(z, t), t))\bigr].

*Implementation:* :class:`~generativeaikit.multimodal.systems.gan_cls.TextGAN`,
:func:`~generativeaikit.multimodal.systems.gan_cls.gan_cls_loss` and
:func:`~generativeaikit.multimodal.systems.gan_cls.train_text_gan`, built on the losses of
:mod:`generativeaikit.adversarial`. MLPs replace the DCGAN networks and a bag of words the
char-CNN-RNN text encoder; :func:`~generativeaikit.multimodal.systems.gan_cls.image_attributes`
reads the colour back off each image, and only the matching-aware discriminator makes
the generator follow it.

*References:* S. Reed, Z. Akata, X. Yan, L. Logeswaran, B. Schiele and H. Lee,
"Generative adversarial text to image synthesis", *ICML*, 2016.

.. minigallery:: ../../examples/multimodal/generation/plot_07_gan_cls.py

2017 -- FiLM: a question rescales the feature maps
--------------------------------------------------

Perez et al. answered visual questions by letting the question predict a scale and a
shift for every channel of every CNN layer,

.. math::

   \mathrm{FiLM}(F_c \mid q) = \gamma_c(q)\, F_c + \beta_c(q).

*Implementation:* :class:`~generativeaikit.multimodal.systems.film.FiLMNet` and
:func:`~generativeaikit.multimodal.systems.film.film`, on yes/no questions from
:func:`~generativeaikit.multimodal.systems.film.make_questions` ("is it red?", "is it in the top
left?"), compared with concatenating the question and with ignoring it
(:data:`~generativeaikit.multimodal.systems.film.CONDITIONINGS`). The questions are one or two
words, not CLEVR's programs, and there is no GRU question encoder.

*References:* E. Perez, F. Strub, H. de Vries, V. Dumoulin and A. Courville, "FiLM:
visual reasoning with a general conditioning layer", arXiv:1709.07871, 2017 (*AAAI*,
2018).

.. minigallery:: ../../examples/multimodal/conditioning/plot_08_film.py

2020 -- ViT: an image is a sequence of patches
----------------------------------------------

Dosovitskiy et al. cut an image into patches, embedded each linearly, prepended a
``[CLS]`` token, added learned positions and ran a plain transformer encoder,

.. math::

   z_0 = [x_\text{cls};\, x_p^1 E;\, \dots;\, x_p^N E] + E_\text{pos}.

*Implementation:* :class:`~generativeaikit.multimodal.systems.vit.ViT`,
:func:`~generativeaikit.multimodal.systems.vit.patches` and
:func:`~generativeaikit.multimodal.systems.vit.train_vit`, classifying all four caption
attributes from ``[CLS]``. Without :math:`E_\text{pos}` the model cannot read position,
and shuffling the patches leaves its answers unchanged. The paper's point, that ViT
beats CNNs only with very large pretraining data, cannot be shown at this size.

*References:* A. Dosovitskiy, L. Beyer, A. Kolesnikov, D. Weissenborn, X. Zhai, T.
Unterthiner, M. Dehghani, M. Minderer, G. Heigold, S. Gelly, J. Uszkoreit and N.
Houlsby, "An image is worth 16x16 words: transformers for image recognition at scale",
arXiv:2010.11929, 2020 (*ICLR*, 2021).

.. minigallery:: ../../examples/multimodal/conditioning/plot_09_vit.py

2021 -- CLIP: contrastive language-image pretraining
----------------------------------------------------

Radford et al. trained an image encoder and a text encoder together so that, in a batch
of :math:`N` pairs, each image picks out its own caption and each caption its own image,

.. math::

   L = -\frac{1}{2N} \sum_i \Bigl[\log \frac{e^{s_{ii}/\tau}}{\sum_j e^{s_{ij}/\tau}}
       + \log \frac{e^{s_{ii}/\tau}}{\sum_j e^{s_{ji}/\tau}}\Bigr],

then classified zero-shot by embedding a caption for each class.

*Implementation:* :class:`~generativeaikit.multimodal.systems.contrastive.DualEncoder`,
:func:`~generativeaikit.multimodal.systems.contrastive.clip_loss` and
:func:`~generativeaikit.multimodal.systems.contrastive.retrieval_accuracy`, with an MLP image
encoder and a bag-of-words text encoder; images of the held-out (colour, shape)
combinations retrieve their caption among all candidates far above chance.

*References:* A. Radford, J. W. Kim, C. Hallacy, A. Ramesh, G. Goh, S. Agarwal, G.
Sastry, A. Askell, P. Mishkin, J. Clark, G. Krueger and I. Sutskever, "Learning
transferable visual models from natural language supervision", *ICML*, 2021.

.. minigallery:: ../../examples/multimodal/alignment/plot_10_clip.py

2021 -- DALL·E: a caption, then image tokens
--------------------------------------------

Ramesh et al. compressed each image to a grid of discrete codes with a discrete VAE and
trained one autoregressive transformer on the caption tokens followed by the image
tokens,

.. math::

   p(t, z) = \prod_i p(t_i \mid t_{<i}) \prod_j p(z_j \mid t, z_{<j}).

*Implementation:* :func:`~generativeaikit.multimodal.systems.tokenized.fit_image_tokenizer`
trains a VQ-VAE from :mod:`generativeaikit.autoencoders` with 4 codes per image, and
:class:`~generativeaikit.multimodal.systems.tokenized.MixedModal` is a ``TinyGPT`` over the
caption words followed by the codes. Generated images have the caption's colour, also
for held-out combinations. There is no CLIP reranking of samples.

*References:* A. Ramesh, M. Pavlov, G. Goh, S. Gray, C. Voss, A. Radford, M. Chen and
I. Sutskever, "Zero-shot text-to-image generation", *ICML*, 2021.

.. minigallery:: ../../examples/multimodal/generation/plot_11_dalle.py

2021 -- SoundStream: residual vector quantization
-------------------------------------------------

Zeghidour et al. built a neural audio codec whose bottleneck is a residual vector
quantizer: each stage quantizes what the earlier stages left over,

.. math::

   r_0 = x, \qquad q_s = Q_s(r_{s-1}), \qquad r_s = r_{s-1} - q_s, \qquad
   \hat x = \sum_s q_s,

so dropping stages trades quality for bitrate in one model. Its codes later became the
audio tokens of language models.

*Implementation:* :func:`~generativeaikit.multimodal.systems.rvq.fit_rvq`,
:func:`~generativeaikit.multimodal.systems.rvq.rvq_encode` and
:func:`~generativeaikit.multimodal.systems.rvq.snr_db`, with k-means codebooks on raw frames of
tones: there is no learned convolutional encoder, decoder or adversarial loss. Each
stage adds :math:`\log_2 K` bits per frame and raises the SNR.

*References:* N. Zeghidour, A. Luebs, A. Omran, J. Skoglund and M. Tagliasacchi,
"SoundStream: an end-to-end neural audio codec", *IEEE/ACM Transactions on Audio,
Speech, and Language Processing* 30, 495--507, 2022 (arXiv:2107.03312, 2021).

.. minigallery:: ../../examples/multimodal/audio/plot_12_soundstream.py

2022 -- Flamingo: gated cross-attention into a frozen LM
--------------------------------------------------------

Alayrac et al. kept a pretrained vision encoder and language model frozen and inserted
new cross-attention layers before the LM blocks, each behind a tanh gate that starts at
zero,

.. math::

   x \leftarrow x + \tanh(\alpha)\, \mathrm{XAttn}(x, V), \qquad \alpha_0 = 0,

so training starts from exactly the frozen LM.

*Implementation:* :class:`~generativeaikit.multimodal.systems.bridges.Flamingo` and
:func:`~generativeaikit.multimodal.systems.bridges.train_bridge` over a frozen
:class:`~generativeaikit.multimodal.systems.vit.ViT` and a frozen caption LM from
:func:`~generativeaikit.multimodal.systems.bridges.caption_lm`. The LM is pretrained on captions
with only some words kept (:func:`~generativeaikit.multimodal.systems.bridges.keywords`), so it
knows the grammar but must guess the attributes; the example checks that closed gates
reproduce it exactly and that the trained bridge beats it. There is no Perceiver
resampler or interleaved few-shot prompting.

*References:* J.-B. Alayrac, J. Donahue, P. Luc, A. Miech et al., "Flamingo: a visual
language model for few-shot learning", *NeurIPS*, 2022.

.. minigallery:: ../../examples/multimodal/bridges/plot_13_flamingo.py

2023 -- BLIP-2: a Q-Former between frozen models
------------------------------------------------

Li et al. bridged a frozen image encoder and a frozen LLM with a Q-Former: a few learned
queries cross-attend to the image features and become a short soft prompt,

.. math::

   P = W\, \mathrm{FFN}\bigl(Q + \mathrm{XAttn}(Q, V)\bigr) \in \mathbb{R}^{m \times d}.

*Implementation:* :class:`~generativeaikit.multimodal.systems.bridges.BLIP2` with two queries in
one layer, trained only on the captioning loss: the paper's first stage of contrastive,
matching and grounded-generation objectives is skipped. The same frozen ViT and LM as
Flamingo.

*References:* J. Li, D. Li, S. Savarese and S. Hoi, "BLIP-2: bootstrapping
language-image pre-training with frozen image encoders and large language models",
*ICML*, 2023.

.. minigallery:: ../../examples/multimodal/bridges/plot_14_blip2.py

2023 -- LLaVA: one linear projection
------------------------------------

Liu et al. showed how little the bridge needs: a linear map sends every vision token
into the LM's word-embedding space, and the projected tokens are prepended to the text,

.. math::

   [W v_1, \dots, W v_N, e(w_1), \dots, e(w_T)] \to \mathrm{LM}.

*Implementation:* :class:`~generativeaikit.multimodal.systems.bridges.LLaVA`, the first stage
only (the projection trained with both models frozen); the second stage, instruction
tuning on generated conversations, has no counterpart here. With under 1k trainable
parameters it is the weakest of the three bridges but still beats the text-only LM on
every attribute.

*References:* H. Liu, C. Li, Q. Wu and Y. J. Lee, "Visual instruction tuning",
*NeurIPS*, 2023.

.. minigallery:: ../../examples/multimodal/bridges/plot_15_llava.py

2023 -- SigLIP: a sigmoid loss for image-text pairs
---------------------------------------------------

Zhai et al. replaced CLIP's batch softmax by an independent binary decision for every
image-caption pair, with a learned temperature :math:`t` and bias :math:`b`,

.. math::

   L = -\frac{1}{N} \sum_{i,j} \log \sigma\bigl(z_{ij}(t\, s_{ij} + b)\bigr), \qquad
   z_{ij} = \begin{cases} 1 & i = j \\ -1 & i \ne j, \end{cases}

which needs no normalization over the batch and works with small batches.

*Implementation:* :func:`~generativeaikit.multimodal.systems.contrastive.siglip_loss` with the
same :class:`~generativeaikit.multimodal.systems.contrastive.DualEncoder` as CLIP, compared with
:func:`~generativeaikit.multimodal.systems.contrastive.clip_loss` at several batch sizes on the
held-out combinations.

*References:* X. Zhai, B. Mustafa, A. Kolesnikov and L. Beyer, "Sigmoid loss for
language image pre-training", *ICCV*, 2023.

.. minigallery:: ../../examples/multimodal/alignment/plot_16_siglip.py

2024 -- Chameleon: early fusion in one vocabulary
-------------------------------------------------

The Chameleon Team at Meta trained one transformer from scratch on interleaved text and
image tokens drawn from a single shared vocabulary, so that the model reads and writes
either modality in any order,

.. math::

   p(x_1, \dots, x_T) = \prod_t p(x_t \mid x_{<t}), \qquad
   x_t \in V_\text{text} \cup V_\text{image}.

*Implementation:* :class:`~generativeaikit.multimodal.systems.tokenized.MixedModal` and
:func:`~generativeaikit.multimodal.systems.tokenized.train_mixed_modal`, trained on both
:data:`~generativeaikit.multimodal.systems.tokenized.ORDERS` (caption then image, image then
caption) at once: one model both draws from captions and captions images. Images are 4
VQ tokens; the paper's QK-norm and other stability changes are not needed at this size.

*References:* Chameleon Team, "Chameleon: mixed-modal early-fusion foundation models",
arXiv:2405.09818, May 2024.

.. minigallery:: ../../examples/multimodal/generation/plot_17_chameleon.py
