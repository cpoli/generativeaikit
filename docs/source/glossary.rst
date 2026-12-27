:orphan:

Glossary
========

Short definitions of the words used across the package. Each entry names the
subpackage that covers it.

.. glossary::
   :sorted:

   token
      The unit a language model reads and predicts: a character, a word or a
      piece of one. See :mod:`generativeaikit.tokens`.

   vocabulary
      The set of all distinct :term:`tokens <token>` a model knows. See
      :mod:`generativeaikit.tokens`.

   byte-pair encoding
      A tokenizer built by repeatedly merging the most frequent pair of
      neighbouring symbols. See :mod:`generativeaikit.tokens`.

   embedding
      The vector that stands for a token, learned so that tokens used alike get
      similar vectors. See :mod:`generativeaikit.tokens`.

   language model
      A rule that gives a probability to every possible next :term:`token`,
      given the ones before. See :mod:`generativeaikit.ngrams`.

   n-gram
      A run of *n* consecutive tokens. An n-gram model predicts the last from
      counts of the first *n* - 1. See :mod:`generativeaikit.ngrams`.

   smoothing
      Moving some probability from n-grams that were seen to those that were
      not, so that nothing is impossible. See :mod:`generativeaikit.ngrams`.

   perplexity
      The exponential of the average :term:`cross-entropy`: the number of
      equally likely choices the model is in effect facing. Lower is better. See
      :mod:`generativeaikit.evaluation`.

   cross-entropy
      The average of minus the log probability that a model gave to what really
      came next; the usual training loss of a language model. See
      :mod:`generativeaikit.neural`.

   logits
      A model's raw scores for each choice, before :term:`softmax` turns them
      into probabilities. See :mod:`generativeaikit.neural`.

   softmax
      The function that turns any list of scores into positive numbers summing
      to one. See :mod:`generativeaikit.neural`.

   autodiff
      Automatic differentiation: recording each operation of a computation so
      that the derivative of the result can be found by replaying it backwards.
      See :mod:`generativeaikit.neural`.

   gradient descent
      Training by small repeated steps against the gradient, the direction in
      which the loss grows fastest. See :mod:`generativeaikit.neural`.

   parameters
      The numbers a model learns. The kit's reference GPT has about 29,000. See
      :mod:`generativeaikit.neural`.

   attention
      A layer in which each position computes a weighted average over other
      positions, with weights it chooses from their content. See
      :mod:`generativeaikit.attention`.

   transformer
      A network of alternating :term:`attention` and per-position layers, joined
      by residual connections. See :mod:`generativeaikit.attention`.

   causal mask
      The rule that a position may attend only to itself and earlier ones, so
      that a model cannot see the token it must predict. See
      :mod:`generativeaikit.attention`.

   context length
      How many tokens a model can take into account at once. See
      :mod:`generativeaikit.attention`.

   recurrent network
      A network that reads a sequence one step at a time and carries a
      fixed-size state forward. See :mod:`generativeaikit.recurrent`.

   state-space model
      A recurrent layer with linear dynamics, which can be computed in parallel
      over the sequence. See :mod:`generativeaikit.recurrent`.

   autoencoder
      A network that compresses its input to a small code and rebuilds it. See
      :mod:`generativeaikit.autoencoders`.

   latent variable
      A hidden quantity from which a model assumes the data were made, such as
      the code of an :term:`autoencoder`. See
      :mod:`generativeaikit.autoencoders`.

   GAN
      Generative adversarial network: a generator trained to fool a
      discriminator that is trained to tell its samples from real data. See
      :mod:`generativeaikit.adversarial`.

   mode collapse
      A generator producing only a few kinds of output and missing the rest. See
      :mod:`generativeaikit.adversarial`.

   normalizing flow
      A generative model made of invertible steps, so that the exact probability
      of a data point can be computed. See :mod:`generativeaikit.flows`.

   diffusion model
      A generative model that learns to undo the gradual addition of noise. See
      :mod:`generativeaikit.diffusion`.

   score
      In generative modelling, the gradient of the log density: the direction in
      which data become more likely. See :mod:`generativeaikit.diffusion`.

   guidance
      Pushing a conditional :term:`diffusion model` further towards its
      condition, at the cost of variety. See :mod:`generativeaikit.diffusion`.

   contrastive learning
      Training so that matching pairs, such as a picture and its caption, score
      higher than mismatched ones. See :mod:`generativeaikit.multimodal`.

   pretraining
      The first and longest stage of training, on plain data with a general
      objective such as predicting the next token. See
      :mod:`generativeaikit.pretraining`.

   scaling law
      A power law relating a model's loss to its size, data or compute. See
      :mod:`generativeaikit.scaling`.

   fine-tuning
      Training a pretrained model further on a narrower task. See
      :mod:`generativeaikit.alignment`.

   LoRA
      Low-rank adaptation: :term:`fine-tuning` only a small low-rank correction
      to each weight matrix. See :mod:`generativeaikit.efficiency`.

   reward model
      A model trained on human preferences to score answers. See
      :mod:`generativeaikit.alignment`.

   RLHF
      Reinforcement learning from human feedback: training a language model to
      raise the score given by a :term:`reward model`. See
      :mod:`generativeaikit.alignment`.

   DPO
      Direct preference optimization: training on preference pairs directly,
      with no separate :term:`reward model`. See
      :mod:`generativeaikit.alignment`.

   verifiable reward
      A reward computed by a checker, such as whether a sum is right, instead of
      by a learned model. See :mod:`generativeaikit.alignment`.

   temperature
      A number dividing the :term:`logits` before sampling. Below 1 the choice
      is safer; above 1 it is more varied. See :mod:`generativeaikit.decoding`.

   nucleus sampling
      Sampling only among the most probable tokens that together reach a
      probability *p*; also called top-p. See :mod:`generativeaikit.decoding`.

   beam search
      Keeping the few best partial sequences at every step instead of one. See
      :mod:`generativeaikit.decoding`.

   speculative decoding
      Letting a small model draft several tokens that the large model checks at
      once, without changing the output distribution. See
      :mod:`generativeaikit.decoding`.

   quantization
      Storing numbers with fewer bits. See :mod:`generativeaikit.efficiency`.

   distillation
      Training a small model to match the output probabilities of a large one.
      See :mod:`generativeaikit.efficiency`.

   mixture of experts
      A layer with many sub-networks of which each token uses only a few. See
      :mod:`generativeaikit.efficiency`.

   chain of thought
      Intermediate steps that a model writes before its answer. See
      :mod:`generativeaikit.reasoning`.

   self-consistency
      Sampling several chains of thought and taking the most common answer. See
      :mod:`generativeaikit.reasoning`.

   retrieval-augmented generation
      Looking up relevant documents and giving them to the model along with the
      question. See :mod:`generativeaikit.tools`.

   agent
      A model in a loop that chooses actions, sees their results and continues.
      Here the environment is simulated. See :mod:`generativeaikit.tools`.

   induction head
      An attention head that, on seeing a token again, attends to what followed
      it last time. See :mod:`generativeaikit.interpretability`.

   probe
      A small classifier trained on a model's internal activations to test what
      information they hold. See :mod:`generativeaikit.interpretability`.

   ablation
      Switching off part of a model to measure what depends on it. See
      :mod:`generativeaikit.interpretability`.

   superposition
      Storing more features than there are dimensions, as directions that
      overlap a little. See :mod:`generativeaikit.interpretability`.

   grokking
      Generalizing suddenly, long after the training data have been memorized.
      See :mod:`generativeaikit.interpretability`.

   calibration
      Agreement between a model's confidence and how often it is right. See
      :mod:`generativeaikit.evaluation`.
