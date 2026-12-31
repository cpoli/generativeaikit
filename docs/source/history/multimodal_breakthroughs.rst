Multimodal models: breakthroughs
================================

.. include:: /_generated/nav/multimodal.rst

.. epigraph::

   "We present a neural network that learns visual concepts from natural language
   supervision."
   -- Radford et al., 2021

A multimodal model has to put two kinds of signal in one place. This page follows the
three ways that has been done. The first is *alignment*: map images and words into one
space, whether by finding the directions in which they correlate most (Hotelling, 1936),
by translating image regions into words with EM (Barnard, 2003), by regressing images onto
word vectors (DeViSE) or by training two encoders against each other on a batch of pairs
(CLIP, SigLIP). Speech and its transcript are aligned in time instead, by summing over
every possible timing (CTC). The second is *conditioning*: one modality steers a network
for the other, as a caption decoder reads image features (Show and Tell, Show, Attend and
Tell), a question decides what to look for in an image (VQA, FiLM), or a caption
conditions a generator (Reed's GAN-CLS, conditional PixelCNN). The third is
*tokens*: once images and sounds are sequences of discrete codes (PixelCNN and WaveNet
generate them one value at a time; VQ-VAE and SoundStream's residual quantizer make the
codes), a single transformer can model text and image tokens together (DALL·E,
Chameleon). Between them sit the bridges of 2022-2023 (Flamingo, BLIP-2, LLaVA), which
leave a pretrained vision encoder and language model frozen and train only the
connection, and the vision transformer that most of them use as the encoder. Two more
encoders change what goes in: wav2vec 2.0 learns speech from sound without transcripts, and
the Perceiver reads pixels and sound with the same network. Three entries are about what
goes wrong: models that answer from habit without looking (VQA), a shared space that is not
quite shared (the modality gap), and objects that are named but not there (POPE).

Almost every image is a synthetic 8x8 coloured shape from
``generativeaikit.datasets.shapes``, with a caption of the fixed grammar "a {size} {colour}
{shape} in the {position}"; only the POPE entry uses scenes of several small icons. Every
sound is made of synthetic tones, including the "speech" of CTC and wav2vec 2.0, whose
symbols are tones of different pitch. Because the grammar is
fixed, a generated caption is scored attribute by attribute, a generated image is read
back by its colour and position, and four (colour, shape) combinations are held out of
training so that every alignment model is tested on pairs it has never seen. The
models have at most about 60k parameters and train in seconds; what they reproduce is
the mechanism and the comparison each paper made, not its scale.

.. contents:: Timeline
   :local:
   :depth: 1

1936 -- Hotelling: canonical correlation analysis
-------------------------------------------------

Hotelling asked how two sets of measurements on the same items are related, his example
being reading and arithmetic scores of schoolchildren. His answer is the pair of weighted
sums, one per set, that correlate the most, then the best pair uncorrelated with the first,
and so on:

.. math::

   \rho_1 = \max_{a, b} \frac{a^\top C_{xy} b}
   {\sqrt{a^\top C_{xx} a}\; \sqrt{b^\top C_{yy} b}}.

The solution is a singular value decomposition of
:math:`C_{xx}^{-1/2} C_{xy} C_{yy}^{-1/2}`. With images on one side and captions on the
other, the weighted sums are a shared space, found without any gradient descent. It was the
standard way to match images and text until neural encoders replaced the weighted sums.

*Implementation:* :func:`~generativeaikit.multimodal.systems.cca.cca` works on data and :func:`~generativeaikit.multimodal.systems.cca.cca_from_covariance` on
covariances, which reproduces the two correlations of Hotelling's own example, 0.3945 and
0.0688. On flattened images and word counts (:func:`~generativeaikit.multimodal.systems.cca.caption_counts`), 100 pairs give
training correlations of 1 that do not hold on new pairs. With 4000 pairs they do, and
:func:`~generativeaikit.multimodal.systems.cca.cca_retrieval` finds the right caption among 500 for 89% of images.

*References:* H. Hotelling, "Relations between two sets of variates", *Biometrika*
**28** (3-4), 321-377, 1936. D. R. Hardoon, S. Szedmak and J. Shawe-Taylor, "Canonical
correlation analysis: an overview with application to learning methods", *Neural
Computation* **16** (12), 2639-2664, 2004.

.. minigallery:: ../../examples/multimodal/alignment/plot_18_cca.py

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

2006 -- CTC: speech recognition without aligned labels
------------------------------------------------------

A recording comes with its transcript, but not with the time of each sound. Graves et al.
let a network output, at every frame, either a symbol or a *blank*, and collapse the result
by merging repeats and then dropping blanks. Many paths :math:`\pi` collapse to the same
transcript :math:`y`, and the loss adds up all of them,

.. math::

   L = -\log \sum_{\pi:\, \mathrm{collapse}(\pi) = y} \; \prod_{t=1}^{T} p_t(\pi_t),

in time proportional to :math:`T` with the forward-backward recursion of hidden Markov
models. The timing is then something the network finds, not something it is given.

*Implementation:* :func:`~generativeaikit.multimodal.systems.ctc.ctc_loss` runs the recursion and its exact gradient,
:func:`~generativeaikit.multimodal.systems.ctc.ctc_posterior` shows which symbol each frame is credited with, and
:class:`~generativeaikit.multimodal.systems.ctc.CTCNet` is a small convolutional network where the paper used a recurrent one. It
transcribes the tones of :func:`~generativeaikit.multimodal.systems.ctc.tone_speech` with 1.3% of symbols wrong
(:func:`~generativeaikit.multimodal.systems.ctc.label_error_rate`), from transcripts alone. Trained frame by frame on a guessed,
evenly spread timing, the same network fails. Trained on the true timing it reaches 13%,
because without a blank a symbol said twice in a row collapses to one. Decoding takes the best
symbol per frame, not the paper's prefix search.

*References:* A. Graves, S. Fernández, F. Gomez and J. Schmidhuber, "Connectionist
temporal classification: labelling unsegmented sequence data with recurrent neural
networks", *ICML*, 369-376, 2006.

.. minigallery:: ../../examples/multimodal/audio/plot_19_ctc.py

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

2015 -- VQA: any question about an image
----------------------------------------

Antol et al. collected images with free questions and answers, so that one model has to find
whatever is asked for instead of describing the image in general. A strong simple model
multiplies features of the image by features of the question,

.. math::

   p(\text{answer} \mid I, q) = \mathrm{softmax}\bigl(W (f(I) \odot g(q))\bigr).

The benchmark also became a warning. Most bananas are yellow, so a model can score well from
the question alone. Goyal et al. balanced the data, with similar images that have different
answers to the same question, and the scores of existing models fell.

*Implementation:* :func:`~generativeaikit.multimodal.systems.vqa.ask_open_questions` asks for the colour, size or position of a
shape, with answers that follow a habit 80% of the time, and :class:`~generativeaikit.multimodal.systems.vqa.VQANet` is the model
above. Without the image it still answers 86% of questions correctly, and 6% once the habits
change. With the image it scores 91%, then 70%; trained on balanced questions, 86% and 85%.
The pixels are noisy, which is what makes the habit worth using. Questions come from three
templates, not from people, and the data are balanced by drawing answers uniformly rather than
by pairing similar images.

*References:* S. Antol, A. Agrawal, J. Lu, M. Mitchell, D. Batra, C. L. Zitnick and D. Parikh,
"VQA: visual question answering", *ICCV*, 2425-2433, 2015. Y. Goyal, T. Khot, D. Summers-Stay,
D. Batra and D. Parikh, "Making the V in VQA matter: elevating the role of image understanding
in visual question answering", *CVPR*, 6325-6334, 2017.

.. minigallery:: ../../examples/multimodal/conditioning/plot_20_vqa.py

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

2020 -- wav2vec 2.0: speech from unlabelled audio
-------------------------------------------------

Transcripts are scarce and recordings are not. Baevski et al. hid stretches of the encoded
sound and trained a transformer to pick, from its context :math:`c_t`, the true quantized
content :math:`q_t` of a hidden frame out of a line-up with distractors from the same
utterance,

.. math::

   L = -\log \frac{\exp(\cos(c_t, q_t) / \kappa)}
   {\sum_{q \in \{q_t\} \cup \text{distractors}} \exp(\cos(c_t, q) / \kappa)}.

Fine-tuned with CTC, the paper's model needs ten minutes of labelled speech for a usable
recognizer. The loss is that of contrastive predictive coding, applied to masked frames.

*Implementation:* :class:`~generativeaikit.multimodal.systems.wav2vec.Wav2Vec` has a convolutional encoder, one learned codebook
and a transformer; :func:`~generativeaikit.multimodal.systems.wav2vec.span_mask` hides the frames and
:func:`~generativeaikit.multimodal.systems.wav2vec.pretrain_wav2vec` trains it on sound alone. It starts from spectral frames, not
the raw waveform, and has one codebook where the paper has two. A linear readout of the
frames (:func:`~generativeaikit.multimodal.systems.wav2vec.readout_error`) stands in for fine-tuning: with 10 labelled utterances
it makes 23% errors, against 37% for the untrained network and 34% for single frames of raw
spectrum. Steady tones are easy, though, and a wider window of raw spectrum does better still,
as the :doc:`exercise </exercises/multimodal>` shows.

*References:* A. Baevski, H. Zhou, A. Mohamed and M. Auli, "wav2vec 2.0: a framework for
self-supervised learning of speech representations", *NeurIPS*, 2020. arXiv:2006.11477.
A. van den Oord, Y. Li and O. Vinyals, "Representation learning with contrastive predictive
coding", arXiv:1807.03748, 2018.

.. minigallery:: ../../examples/multimodal/audio/plot_21_wav2vec.py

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

2021 -- Perceiver: one network for any input
--------------------------------------------

A transformer compares every input element with every other, which is hopeless for the 50,000
pixels of a photograph, so each modality had its own architecture to shrink it first. Jaegle
et al. let a small array of :math:`N` learned latents read the :math:`M` input elements by
cross-attention, and think among themselves in between:

.. math::

   \underbrace{O(M^2)}_{\text{self-attention}} \;\longrightarrow\;
   \underbrace{O(M N)}_{\text{reading}} + \underbrace{O(N^2)}_{\text{thinking}},
   \qquad N \ll M.

The input is a plain set of elements, each tagged with its position and modality, so pixels,
sound and both together go through the same network. Flamingo's image resampler and
BLIP-2's Q-Former use the same idea.

*Implementation:* :class:`~generativeaikit.multimodal.systems.perceiver.Perceiver` with 8 latents reads the input twice with shared
weights. :func:`~generativeaikit.multimodal.systems.perceiver.image_elements` and :func:`~generativeaikit.multimodal.systems.perceiver.audio_elements` turn pixels and
stretches of sound into elements with Fourier position features. Asked for a shape and a tone at
once, it is right 88% of the time with both inputs and about 25% with either alone, and
shuffling the elements changes nothing. :func:`~generativeaikit.multimodal.systems.perceiver.attention_pairs` counts the saving. The
paper's version has 512 latents and is trained on ImageNet, audio with video, and point clouds.

*References:* A. Jaegle, F. Gimeno, A. Brock, A. Zisserman, O. Vinyals and J. Carreira,
"Perceiver: general perception with iterative attention", *ICML*, 2021.
arXiv:2103.03206.

.. minigallery:: ../../examples/multimodal/conditioning/plot_22_perceiver.py

2022 -- Modality gap: the shared space has two halves
-----------------------------------------------------

CLIP is said to put images and texts in one space. Liang et al. looked, and found two separate
clouds. They measured the distance between the mean image and the mean text embedding, both
of unit length,

.. math::

   \Delta = \Bigl\| \frac{1}{n} \sum_i x_i - \frac{1}{n} \sum_i y_i \Bigr\|,

and traced it to two causes. An untrained network maps all its inputs into a narrow cone, so
two encoders start in two different cones. The contrastive loss then does little to join them
when its temperature is low. Moving the clouds changes accuracy, and closing the gap is not
always best.

*Implementation:* :func:`~generativeaikit.multimodal.systems.modality_gap.modality_gap` and :func:`~generativeaikit.multimodal.systems.modality_gap.cone_cosine`
measure the gap and the cones of CLIP's
:class:`~generativeaikit.multimodal.systems.contrastive.DualEncoder` on the synthetic pairs. The gap is 0.79 before training; it
falls to 0.05 at temperature 0.2 and stays at 0.62 at 0.01.
:func:`~generativeaikit.multimodal.systems.modality_gap.shift_along_gap` moves the clouds, and matching accuracy is best with the
gap slightly wider than training left it. The temperature is fixed here, where CLIP learns it.

*References:* W. Liang, Y. Zhang, Y. Kwon, S. Yeung and J. Zou, "Mind the gap: understanding
the modality gap in multi-modal contrastive representation learning", *NeurIPS*, 2022.
arXiv:2203.02053.

.. minigallery:: ../../examples/multimodal/alignment/plot_23_modality_gap.py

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

2023 -- POPE: polling a model for objects that are not there
------------------------------------------------------------

Models that describe images fluently also mention things that are not in them. Rohrbach et al.
counted such words in captions; Li et al. found a simpler and steadier test, a poll. Ask "is
there a fork in the image?" for objects that are there and as many that are not, and choose
the absent ones *at random*, among the most *popular* objects, or among those that usually
accompany what is in the image (*adversarial*). The share of absent objects said to be there,

.. math::

   h = P(\text{"yes"} \mid \text{object absent}),

rose from the first choice to the last in the models they tested: part of what looks like
seeing is expecting.

*Implementation:* :func:`~generativeaikit.multimodal.systems.hallucination.object_scenes` draws scenes in which plates come with
forks and roads with cars, :func:`~generativeaikit.multimodal.systems.hallucination.pope_questions` makes the three polls and
:func:`~generativeaikit.multimodal.systems.hallucination.poll_scores` scores them. :class:`~generativeaikit.multimodal.systems.hallucination.ObjectPoller` is a small
classifier of noisy images, not a language model. It invents 4.5%, 7.1% and 9.5% of absent
objects in the three polls. An absent object is "seen" 35% of the time when its companion is in
the image and 3% when it is not. Trained on scenes without such pairs, the model loses this
pattern, but it makes more mistakes overall because it has no context to help it.

*References:* Y. Li, Y. Du, K. Zhou, J. Wang, W. X. Zhao and J.-R. Wen, "Evaluating object
hallucination in large vision-language models", *EMNLP*, 292-305, 2023. A. Rohrbach,
L. A. Hendricks, K. Burns, T. Darrell and K. Saenko, "Object hallucination in image
captioning", *EMNLP*, 4035-4045, 2018.

.. minigallery:: ../../examples/multimodal/bridges/plot_24_pope.py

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
