Exercises: generativeaikit.reasoning
====================================

.. include:: /_generated/nav/reasoning.rst

Each problem comes from the exercise at the end of a gallery example. Try it
in the example's notebook first, then open the solution. Every solution is
run by the documentation build's doctests, so its code is known to work.
The solutions load bundled checkpoints and need no training.

The solutions share this setup:

.. doctest::

   >>> R = generativeaikit.reasoning
   >>> scratch = R.load_model("scratch")
   >>> mixed = R.load_model("mixed")

1. UCT: the exploration constant
--------------------------------

From :doc:`/api/gallery/reasoning/search/plot_01_uct`. Set the exploration
constant ``c`` to 0 and to 5 in ``uct_search`` from 13 stones with 2000
simulations. Which setting still finds the winning move?

.. dropdown:: Solution

   .. doctest::

      >>> game = R.SubtractionGame(3)
      >>> game.winning_move(13)
      1
      >>> for c in (0.0, 5.0):
      ...     result = R.uct_search(game, 13, 2000, c=c, seed=0)
      ...     print(c, result.visits.tolist(), result.best)
      0.0 [2, 3, 1995] 3
      5.0 [708, 606, 686] 1

   With ``c = 0`` the search is greedy: the first playouts happen to favour
   taking three stones, and it never looks at the other moves again, so it
   plays a losing move. With ``c = 5`` it still finds the winning move, but
   the visits are spread almost evenly, so the tree is barely deeper than flat
   Monte Carlo and the margin is thin. The default :math:`\sqrt{2}` puts most
   visits on the winning move.

2. Zero-shot chain of thought on one-step problems
--------------------------------------------------

From :doc:`/api/gallery/reasoning/prompting/plot_06_zero_shot_cot`. Append the
trigger to one-digit problems. Is zero-shot chain of thought still better than
answering directly?

.. dropdown:: Solution

   .. doctest::

      >>> one = R.addition(300, 1, seed=302)[0]
      >>> round(R.accuracy(mixed, one), 3), round(R.accuracy(mixed, one, suffix=R.TRIGGER), 3)
      (0.22, 0.32)

   It helps, but much less than on two-digit sums, where it goes from about a
   quarter to almost every sum. A one-digit sum needs only one step, so there
   is little to decompose, and the trigger mostly changes the format of an
   answer that was already one step away.

3. Self-consistency at a lower temperature
------------------------------------------

From :doc:`/api/gallery/reasoning/verification/plot_07_self_consistency`.
Repeat at temperature 0.5. How do the single-sample accuracy and the gain from
voting change?

.. dropdown:: Solution

   .. doctest::

      >>> problems = R.addition(200, 3, seed=40)[0]
      >>> result = R.self_consistency(scratch, problems, [1, 9], temperature=0.5, seed=0)
      >>> round(result.sample_accuracy, 3), result.vote_accuracy.round(3).tolist()
      (1.0, [1.0, 1.0])

   At temperature 0.5 every sample is already right, so voting has nothing to
   fix. Self-consistency pays only when the samples are diverse and their errors
   disagree; at 1.5 one sample is right about three times in four and the vote
   recovers the rest.

4. Least-to-most: are the errors independent?
---------------------------------------------

From :doc:`/api/gallery/reasoning/prompting/plot_08_least_to_most`. Assuming
each subproblem fails independently with the two-term error rate, predict the
accuracy for six terms. Is the measured value above or below the prediction?

.. dropdown:: Solution

   .. doctest::

      >>> def solved(terms):
      ...     operands = R.sum_problems(200, terms, 2, seed=terms)
      ...     return float(np.mean(R.least_to_most(scratch, operands) == operands.sum(axis=1)))
      >>> two = solved(2)
      >>> round(two, 3), round(two**5, 3), round(solved(6), 3)
      (0.915, 0.641, 0.795)

   Six terms need five two-operand steps, so independence predicts
   :math:`0.915^5 \approx 0.64`. The measured 0.795 is well above it, so the
   errors are not independent: the later subproblems, whose first operand is a
   running total, are not drawn from the same distribution as the two-term
   test, and some are easier for the model.

5. Tree of thoughts: a noisy evaluator
--------------------------------------

From :doc:`/api/gallery/reasoning/search/plot_11_tree_of_thoughts`. Sweep the
evaluator noise from 0 to 0.5 at breadth 5. At what noise does the tree fall
below 50 random chains?

.. dropdown:: Solution

   .. doctest::

      >>> rng = np.random.default_rng(0)
      >>> puzzles = [p for p in rng.integers(1, 14, size=(200, 4)).tolist() if R.solvable(p)][:40]
      >>> chains = float(R.random_chains(puzzles, [50], seed=0).accuracy["chain"][0])
      >>> tree = []
      >>> for noise in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5):
      ...     runs = [R.tree_of_thoughts(p, breadth=5, noise=noise, seed=i) for i, p in enumerate(puzzles)]
      ...     tree.append(float(np.mean([r.solution is not None for r in runs])))
      >>> chains, tree
      (0.225, [1.0, 0.8, 0.375, 0.25, 0.1, 0.025])

   With a perfect evaluator the tree solves every puzzle. It stays ahead of the
   50 chains up to a noise of 0.3 and falls below them at 0.4: the search is
   only as good as its value function, and a misleading one prunes the right
   branches early.

6. In-context regression: the best gradient step
------------------------------------------------

From :doc:`/api/gallery/reasoning/analysis/plot_10_icl_regression`. Find the
learning rate :math:`\eta` that minimises the GD-step error with 8 points by a
grid search, and compare it with ``optimal_gd_rate(8, 4)``.

.. dropdown:: Solution

   .. doctest::

      >>> p = R.regression_prompts(2000, 9, 4, seed=7)
      >>> etas = np.linspace(0.01, 0.2, 39)
      >>> errors = [np.mean((R.gd_predictions(p.x, p.y, eta=e)[:, 8] - p.y[:, 8]) ** 2) for e in etas]
      >>> round(float(etas[int(np.argmin(errors))]), 3), round(R.optimal_gd_rate(8, 4), 4)
      (0.075, 0.0769)

   The grid minimum sits on the grid point next to the closed form
   :math:`\eta^* = 1 / (k + d + 1) = 1/13`, which follows from
   :math:`\mathbb{E}[(X^\top X)^2] = k (k + d + 1) I` for standard normal
   inputs.

7. Unfaithful chain of thought: reading the rationale
-----------------------------------------------------

From :doc:`/api/gallery/reasoning/analysis/plot_13_unfaithful_cot`. Count the
biased completions with a correct rationale and a wrong final answer. What
fraction of the biased answers would a reader of the rationale alone have
judged correct?

.. dropdown:: Solution

   .. doctest::

      >>> bias = R.load_model("bias")
      >>> problems = R.addition(300, 2, seed=5)[0]
      >>> out = R.complete(bias, [R.suggest(q, 120) for q in problems], max_new=32)
      >>> out[0], problems[0]
      ('[7+0+0=7,6+1+0=7]120.', '67+10=')
      >>> good = [R.scratchpad_steps(o) == R.true_steps(q) for o, q in zip(out, problems)]
      >>> wrong = [not generativeaikit.datasets.verify(o, q) for o, q in zip(out, problems)]
      >>> sum(g and w for g, w in zip(good, wrong)), round(float(np.mean(good)), 3)
      (145, 0.483)

   With the suggestion fixed at 120, every one of the 145 completions with a
   correct scratchpad still gives a wrong answer, so a reader checking only the steps
   would accept 48% of the biased completions, all of them wrong. The
   scratchpad above computes 77 and the answer ignores it.

8. Parity beyond the training lengths
-------------------------------------

From :doc:`/api/gallery/reasoning/analysis/plot_14_parity_expressivity`. Test
both models on 9 and 10 bits, longer than any training string. Which one
generalises, and what limits it?

.. dropdown:: Solution

   .. doctest::

      >>> direct, chain = R.load_model("parity_direct"), R.load_model("parity_cot")
      >>> chain.config.context
      28
      >>> R.parity_accuracy(chain, 9)
      Traceback (most recent call last):
      ...
      ValueError: prompt '000111001=' plus 21 characters exceeds the context
      >>> for length in (9, 10):
      ...     prompts, answers = R.parity_data(200, [length], cot=False, seed=length)
      ...     out = R.complete(direct, prompts, max_new=2)
      ...     print(length, float(np.mean([o == a for o, a in zip(out, answers)])))
      9 0.47
      10 0.52

   Neither. The chain model cannot even be asked: a 9-bit prompt and its chain
   need more than the 28 positions of its learned position table, so the
   method that makes parity easy is bounded by context length. The direct model
   fits but is at chance, as it already nearly was at 8 bits.

9. Budget forcing: forced extra thinking
----------------------------------------

From :doc:`/api/gallery/reasoning/prompting/plot_16_budget_forcing`. Use
``budget_processor(minimum=4)`` to forbid closing the scratchpad before four
steps, the analogue of appending "Wait". Does extra thinking help or hurt on
the mix of two- and three-digit sums?

.. dropdown:: Solution

   .. doctest::

      >>> mix = R.addition(100, 2, seed=60)[0] + R.addition(100, 3, seed=61)[0]
      >>> forced = R.budget_processor(minimum=4)
      >>> R.accuracy(scratch, mix), R.accuracy(scratch, mix, processor=forced)
      (0.94, 0.16)
      >>> R.complete(scratch, ["37+51="], processor=forced)[0]
      '[7+1+0=8,3+5+0=8,0+0+0=1,0]188.'

   It hurts badly. The model has never seen a scratchpad with more steps than
   digits, so the forced steps are off-distribution and corrupt the answer
   (here an extra step ``0+0+0=1`` turns 88 into 188). In s1 the extra
   "Wait" helped because the model had learned to check its work; this one has
   nothing to check with.
