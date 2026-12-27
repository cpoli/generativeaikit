:orphan:

Quickstart: four models in four domains
=======================================

We will count letters, train a GPT, find the part of a transformer that copies, and
turn noise into data. You need basic Python, but no machine-learning background.
Read :doc:`/start_here` first if tokens, losses or attention are unfamiliar.

Install
-------

With Python 3.10 or newer, in a virtual environment:

.. code-block:: bash

   python -m venv .venv
   source .venv/bin/activate          # on Windows: .venv\Scripts\activate
   python -m pip install "generativeaikit[plot]" jupyterlab

JupyterLab runs the notebooks. To work on the package itself, clone the
repository and install it in editable mode with ``pip install -e ".[dev]"``
instead. The same steps are in the `quickstart notebook
<https://colab.research.google.com/github/cpoli/generativeaikit/blob/main/notebooks/quickstart.ipynb>`__,
which runs in Colab with nothing installed.

Every example below starts from:

.. code-block:: python

   import numpy as np

   from generativeaikit import datasets, neural as nn

Every random choice takes an explicit ``seed``. Trained numbers can differ in the
last digits between machines, so the checks below leave a margin.

1. Count letters
----------------

An n-gram model predicts the next character from the few before it, using counts
alone. *Perplexity* is the number of equally likely characters it is in effect
choosing between: 84 for a blind guess on this text.

.. doctest::

   >>> from generativeaikit import datasets, ngrams
   >>> train, val = datasets.shakespeare("train"), datasets.shakespeare("val")
   >>> tok = datasets.CharTokenizer.from_text(train + val)
   >>> vocab = len(tok.chars)
   >>> vocab
   84
   >>> ids, held_out = tok.encode(train), tok.encode(val)
   >>> for order in (1, 2, 3, 5):
   ...     model = ngrams.kneser_ney(ids, vocab, order)
   ...     print(order, round(ngrams.perplexity(model, held_out), 1))
   1 26.8
   2 12.9
   3 8.5
   5 5.6

See :doc:`/history/ngrams_breakthroughs` for Markov, Shannon and smoothing.

2. Train a GPT
--------------

The reference ``TinyGPT`` learns the same task by gradient descent. Five hundred
steps take a few seconds.

.. doctest::

   >>> from generativeaikit import neural as nn
   >>> gpt = nn.TinyGPT.from_config(nn.TINY_25K, seed=0)
   >>> batches = datasets.batches(ids, context=32, batch=16, seed=0)
   >>> run = nn.train(gpt, batches, lambda m, b: m.loss(b.x, b.y),
   ...                nn.AdamW(gpt.parameters(), lr=3e-3), steps=500, seed=0)
   >>> bool(run.losses[0] > 4.3), bool(run.losses[-20:].mean() < 2.6)
   (True, True)

A loss of 2.4 is a perplexity of about 11, still worse than counting five
characters: neural models win with more parameters, data and context, which is the
subject of :doc:`/history/scaling_breakthroughs`.

3. Find the part that copies
----------------------------

Show a small bundled transformer a random sequence twice. It cannot know the first
copy, but in the second it can look back. The attention heads that do so
are called *induction heads*, and their score is the attention they give to the
token that came next last time.

.. doctest::

   >>> from generativeaikit import interpretability as interp
   >>> from generativeaikit.interpretability.utils.checkpoints import checkpoint, unpack
   >>> copier = unpack(checkpoint("induction"), "model")
   >>> seq = interp.repeated_tokens(64, 12, 16, seed=99)
   >>> layer = "blocks.1.attn.hook_pattern"
   >>> logits, cache = interp.run_with_cache(copier, seq, names=[layer])
   >>> interp.induction_scores(cache[layer], 12).round(1).tolist()
   [0.7, 0.6, 0.7, 0.1]

Three of the four heads in the second layer do it. See
:doc:`/history/interpretability_breakthroughs`.

4. Turn noise into data
-----------------------

A diffusion model learns to predict the noise that was added to a data point. Run
backwards from pure noise, it makes new points. Here the data are eight small
clusters on a ring, and the class label picks one.

.. doctest::

   >>> from generativeaikit import diffusion as df
   >>> angle = np.arange(8) * np.pi / 4
   >>> ring = df.GaussianMixture(2 * np.c_[np.cos(angle), np.sin(angle)], np.ones(8) / 8, 0.1)
   >>> schedule = df.linear_schedule(200, 1e-3, 0.05)
   >>> net = df.ScoreMLP(2, 64, n_classes=8, rng=0)
   >>> noise = np.random.default_rng(0)
   >>> def points(rng):
   ...     label = rng.integers(8, size=256)
   ...     return ring.means[label] + 0.1 * rng.normal(size=(256, 2)), label
   >>> run = nn.train(net, points,
   ...                lambda m, b: df.ddpm_loss(m, b[0], schedule, noise, b[1], 0.2, 8),
   ...                nn.Adam(net.parameters(), lr=3e-3), steps=2000, seed=0)
   >>> start = np.random.default_rng(1).normal(size=(800, 2))
   >>> made = df.ddim_sample(df.model_eps(net, 200, 2), start, df.respace(schedule, 20)).x
   >>> bool(df.mode_coverage(made, ring)[2] > 0.9)
   True

More than nine points in ten land in the cluster we asked for, in 20 steps. See
:doc:`/history/diffusion_breakthroughs`.

Next steps
----------

* Every subpackage has ``visualizers`` or gallery code that draws its results; the
  :doc:`gallery </examples/index>` shows them all.
* The :doc:`tutorials </tutorials/index>` cross several subpackages.
* The :doc:`exercises </exercises/index>` come with worked solutions.
* The :doc:`/glossary` explains the vocabulary.
