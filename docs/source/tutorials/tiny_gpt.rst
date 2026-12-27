One TinyGPT end to end
======================

A language model goes through the same stages whatever its size: choose tokens,
pretrain on text, measure, sample, and then train further towards a goal. This
page takes a GPT of about 29,000 parameters through all five. It will not write
good Shakespeare; it will show what each stage changes.

1. Tokens
---------

A model reads integers. The simplest tokenizer gives each character its own.

.. doctest::

   >>> from generativeaikit import datasets, tokens
   >>> train, val = datasets.shakespeare("train"), datasets.shakespeare("val")
   >>> tok = datasets.CharTokenizer.from_text(train + val)
   >>> len(tok.chars)
   84
   >>> tok.decode(tok.encode("To be")) == "To be"
   True

Byte-pair encoding instead merges frequent neighbours, so common words need fewer
tokens and the model sees further back for the same context length.

.. doctest::

   >>> bpe = tokens.train_bpe(train[:50_000], 200)
   >>> phrase = "the king shall speak"
   >>> len(phrase), len(bpe.encode(phrase))
   (20, 10)
   >>> bpe.decode(bpe.encode(phrase)) == phrase
   True

We keep characters below, because 84 symbols suit a tiny model.

2. Pretraining
--------------

Pretraining asks one thing at every position: predict the next token. The loss is
the average of :math:`-\ln p(\text{next})`, so an untrained model starts near
:math:`\ln 84 = 4.43`.

.. doctest::

   >>> from generativeaikit import neural as nn
   >>> untrained = nn.TinyGPT.from_config(nn.TINY_25K, seed=0)
   >>> model = nn.TinyGPT.from_config(nn.TINY_25K, seed=0)
   >>> batches = datasets.batches(tok.encode(train), context=32, batch=16, seed=0)
   >>> run = nn.train(model, batches, lambda m, b: m.loss(b.x, b.y),
   ...                nn.AdamW(model.parameters(), lr=3e-3), steps=500, seed=0)
   >>> bool(run.losses[0] > 4.3), bool(run.losses[-20:].mean() < 2.6)
   (True, True)

3. Evaluation
-------------

Training loss can flatter a model, so measure on text it never saw. Bits per
character is the loss in base 2; the uniform guess costs
:math:`\log_2 84 = 6.39` bits.

.. doctest::

   >>> from generativeaikit import evaluation, pretraining
   >>> held_out = next(datasets.batches(tok.encode(val), context=32, batch=64, seed=1))
   >>> def bits(m):
   ...     with nn.no_grad():
   ...         losses = pretraining.token_losses(m, held_out.x).data
   ...     return evaluation.bits_per_character(-losses.ravel())
   >>> round(bits(untrained), 1)
   6.4
   >>> 3.3 < bits(model) < 3.9
   True

Shannon estimated in 1951 that people need about one bit per letter of English
(:doc:`/history/ngrams_breakthroughs`). Most of the gap is what larger models close.

4. Decoding
-----------

The model gives probabilities; a decoding rule turns them into text. Taking the
most probable character every time (``temperature=0``) falls into a loop, while
sampling does not.

.. doctest::

   >>> from generativeaikit import decoding
   >>> lm = decoding.GPTLM(model)
   >>> prompt = tok.encode("ROMEO")
   >>> greedy = tok.decode(decoding.generate(lm, prompt, 60, temperature=0).tokens)
   >>> sampled = tok.decode(decoding.generate(lm, prompt, 60, rng=0, top_p=0.8).tokens)
   >>> greedy.count(" the") >= 3
   True
   >>> len(set(sampled)) > len(set(greedy))
   True

On our machine greedy decoding writes ``the the the the the``. Repetition of
this kind also affects large models, and is what nucleus sampling
(``top_p``) was designed for: see :doc:`/history/decoding_breakthroughs`.

5. Alignment
------------

Predicting text is not the same as being right. For the last stage, change the
task to one with checkable answers: three-digit addition. The package bundles a
TinyGPT pretrained on sums (``"base"``) and the same model after supervised
fine-tuning on worked examples (``"sft"``).

.. doctest::

   >>> from generativeaikit import alignment
   >>> test = alignment.addition_prompts(300, seed=1)
   >>> def accuracy(policy):
   ...     out = alignment.sample(policy, test.tokens, 32, np.random.default_rng(0))
   ...     return float(np.mean(alignment.verifiable_reward(out.responses, test.problems)))
   >>> policy = alignment.load_policy("sft")
   >>> before = accuracy(policy)
   >>> accuracy(alignment.load_policy("base")) < before
   True

Now let the model practise. It samples several answers per problem, a checker marks
each one right or wrong, and GRPO raises the probability of the answers that beat
their group's average. No one shows it a solution.

.. doctest::

   >>> practice = alignment.optimize_policy(
   ...     policy, alignment.addition_prompts(512, seed=11), alignment.verifiable_reward,
   ...     method="grpo", steps=40, batch=8, group=8, max_new=32, lr=3e-4, seed=0)
   >>> accuracy(policy) > before + 0.15
   True

On our machine accuracy on 300 test problems goes from 0.33 (base) to 0.52 (after
fine-tuning) to 0.81 (after 40 steps of practice).

What this shows
---------------

* Each stage has its own objective: compression for the tokenizer, next-token loss
  for pretraining, a verified answer for reinforcement learning.
* The model fixes the probabilities, but the decoding rule decides how the text
  reads.
* A reward is only as good as its checker. Addition is easy to check; for tasks
  that are not, see reward overoptimization in
  :doc:`/history/alignment_breakthroughs`.
