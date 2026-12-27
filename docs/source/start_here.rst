:orphan:

Start here: language models without the jargon
==============================================

You do not need a background in machine learning to read this course. Basic
Python helps when running the experiments, but you can first read the
explanations and figures without running anything. Every model here is small
enough to train on a laptop, and nothing calls an online service.

One sentence, many questions
----------------------------

Imagine typing "To be, or not to" and asking a program for the next word. Each
step between your sentence and its answer raises a different question, and each
question belongs to a different subpackage:

* **How does text become numbers?** It is cut into pieces called *tokens*:
  letters, words or something in between (:mod:`generativeaikit.tokens`).
* **What is a language model?** A rule that gives every possible next token a
  probability. The simplest one counts what followed the same few letters
  before (:mod:`generativeaikit.ngrams`).
* **How can a program learn that rule?** A *neural network* starts with random
  numbers and nudges them, step by step, so that the right token becomes more
  probable (:mod:`generativeaikit.neural`).
* **How does it use words from far back?** *Attention* lets each position look
  up earlier positions and copy what it needs (:mod:`generativeaikit.attention`).
* **How is a token chosen from the probabilities?** Always taking the most
  probable one repeats itself; sampling adds variety
  (:mod:`generativeaikit.decoding`).
* **How does a text predictor become an assistant?** It is trained further on
  what people prefer, or on answers that can be checked
  (:mod:`generativeaikit.alignment`).
* **Can we see what it learned?** Sometimes one small part has a job we can
  name and switch off (:mod:`generativeaikit.interpretability`).
* **How do we know it is any good?** That needs a measurement
  (:mod:`generativeaikit.evaluation`).

Images follow the same pattern. A *diffusion* model learns to remove a little
noise, and starting from pure noise it ends with a picture
(:mod:`generativeaikit.diffusion`).

Try a language model made of counts
-----------------------------------

Take a short text, and count which letter follows which.

.. doctest::

   >>> from generativeaikit import datasets, ngrams
   >>> text = "to be or not to be"
   >>> tok = datasets.CharTokenizer.from_text(text)
   >>> model = ngrams.maximum_likelihood(tok.encode(text), len(tok.chars), 2)
   >>> def chance(letter, after):
   ...     p = model.prob(tok.encode(after)[None], tok.encode(letter))
   ...     return round(float(p[0]), 2)
   >>> chance("e", after="b")
   1.0
   >>> chance("o", after="t")
   0.67

After ``b`` this text always has ``e``. After ``t`` it has ``o`` two times out
of three. That table of chances is already a language model, and
Markov made one by hand in 1913.

Try a small neural network
--------------------------

The bundled GPT has about 29,000 adjustable numbers, called *parameters*. Before
training it knows nothing, so its *loss*, a score of its surprise at the real next
letter, is that of a blind guess among 84 characters.

.. doctest::

   >>> import math
   >>> from generativeaikit import neural as nn
   >>> gpt = nn.TinyGPT.from_config(nn.TINY_25K, seed=0)
   >>> gpt.num_parameters()
   29184
   >>> x = np.random.default_rng(0).integers(0, 84, size=(64, 32))
   >>> abs(gpt.loss(x[:, :-1], x[:, 1:]).item() - math.log(84)) < 0.1
   True

Training lowers that score. The :doc:`/quickstart` does it in a few seconds.

Where next
----------

* :doc:`/quickstart` -- four small models in four domains.
* :doc:`/glossary` -- the words used across the package.
* :doc:`/tutorials/index` -- longer routes through several subpackages.
* :doc:`/history/index` -- how each idea was found, in order.
