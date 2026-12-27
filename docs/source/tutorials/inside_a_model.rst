Inside a trained model
======================

A trained transformer is a pile of numbers, but some of its parts have jobs we can
name. This page finds the two-step circuit that lets a small model repeat a pattern
it has just seen, and then tests the finding by switching parts off. The model is
bundled: two layers of four attention heads, no MLPs, about 10,000 parameters.

1. A behaviour to explain
-------------------------

Show the model a random sequence of 12 tokens, twice. Nothing predicts the first
copy, but the second repeats it.

.. doctest::

   >>> from generativeaikit import interpretability as interp
   >>> from generativeaikit.interpretability.utils.checkpoints import checkpoint, unpack
   >>> model = unpack(checkpoint("induction"), "model")
   >>> model.num_parameters()
   9984
   >>> half = 12
   >>> ids = interp.repeated_tokens(64, half, 16, seed=99)
   >>> patterns = ["blocks.0.attn.hook_pattern", "blocks.1.attn.hook_pattern"]
   >>> logits, cache = interp.run_with_cache(model, ids, names=patterns)
   >>> right = logits.data[:, :-1].argmax(-1) == ids[:, 1:]
   >>> bool(right[:, : half - 1].mean() < 0.1), bool(right[:, half:].mean() > 0.8)
   (True, True)

It guesses the first copy at chance and gets four tokens in five of the second.

2. Look at the attention
------------------------

``run_with_cache`` also recorded where every head looked. Two scores summarize it:
how much a head attends to the token just before, and how much, on seeing a token
again, it attends to what *followed* that token the first time.

.. doctest::

   >>> interp.previous_token_scores(cache[patterns[0]]).round(1).tolist()
   [0.5, 0.1, 0.4, 0.9]
   >>> interp.induction_scores(cache[patterns[1]], half).round(1).tolist()
   [0.7, 0.6, 0.7, 0.1]

Head 3 of layer 0 is a *previous-token head*. Heads 0, 1 and 2 of layer 1 are
*induction heads*. Elhage and co-workers proposed how they combine: the first
writes "the token before me was A" at each position, and the second searches for
that note when it sees A again. In the sequence ``A B ... A`` it lands on ``B``.

3. Switch parts off
-------------------

A pattern that looks right is a hypothesis. To test it, zero the attention of
chosen heads during the run and measure the behaviour again.

.. doctest::

   >>> def without(layer, heads):
   ...     keep = np.ones((4, 1, 1))
   ...     keep[heads] = 0.0
   ...     out, seen = interp.run_with_cache(
   ...         model, ids, names=patterns,
   ...         fns={patterns[layer]: lambda pattern, name: pattern * keep})
   ...     hit = out.data[:, half:-1].argmax(-1) == ids[:, half + 1 :]
   ...     return float(hit.mean()), interp.induction_scores(seen[patterns[1]], half)
   >>> without(0, [3])[0] < 0.25
   True
   >>> without(0, [0, 1, 2])[0] > 0.75
   True

Removing the one previous-token head destroys the copying; removing the other three
heads of its layer hardly matters. The claim was about a *circuit*, so look at the
induction heads while the previous-token head is off:

.. doctest::

   >>> bool(without(0, [3])[1][:3].max() < 0.3)
   True

Nothing in layer 1 was touched, yet its induction scores fall from about 0.65 to
0.2: these heads were reading what head 3 wrote.

4. Redundancy
-------------

Now remove the induction heads, one at a time and then together.

.. doctest::

   >>> all(without(1, [h])[0] > 0.6 for h in (0, 1, 2))
   True
   >>> without(1, [0, 1, 2])[0] < 0.25
   True

Each head alone costs little, because the others still copy. Testing heads only one
at a time would have missed how much the three matter together.

What this shows
---------------

* Attention patterns suggest an explanation; an intervention tests it.
* A single ablation measures what the rest of the model cannot replace, not what a
  part does.
* The circuit spans two layers, which is why one-layer attention-only models cannot
  copy this way.

See :doc:`/history/interpretability_breakthroughs` for activation patching,
superposition and sparse autoencoders, and
:doc:`/exercises/interpretability` for practice.
