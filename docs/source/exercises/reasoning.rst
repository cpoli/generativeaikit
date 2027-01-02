Exercises: generativeaikit.reasoning
====================================

.. include:: /_generated/nav/reasoning.rst

Each problem comes from the exercise at the end of a gallery example. Try it
in the example's notebook first, then open the solution. Every solution is
run by the documentation build's doctests, so its code is known to work.
Most solutions load bundled checkpoints; three train a tiny model for a few seconds.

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

10. AlphaZero: policy or value
------------------------------

From :doc:`/api/gallery/reasoning/search/plot_17_alphazero`. Which table does
the search need? Run ``puct_search`` with 4 simulations using the trained policy
with the untrained value, and the reverse.

.. dropdown:: Solution

   .. doctest::

      >>> h = R.train_self_play(game, 21, iterations=10, seed=0)
      >>> wins = [s for s in range(5, 22) if game.winning_move(s)]
      >>> def found(policy, value):
      ...     best = [R.puct_search(game, s, 4, policy, value).best for s in wins]
      ...     return float(np.mean([b == game.winning_move(s) for b, s in zip(best, wins)]))
      >>> round(found(h.policy[0], h.value[0]), 2)
      0.38
      >>> found(h.policy[-1], h.value[0]), found(h.policy[0], h.value[-1])
      (1.0, 1.0)

   Either one is enough in this game. A trained policy sends the simulations to the
   winning move, and a trained value recognises the lost position that the move
   leaves behind. In Go neither is ever exact, and the two correct each other.

11. Implicit Bayes: more concepts
---------------------------------

From :doc:`/api/gallery/reasoning/analysis/plot_18_implicit_bayes`. The model must
tell the concepts apart. Compare mixtures of 2, 8 and 32 concepts at 0, 2 and 8
examples of 3 tokens. What happens to the accuracy?

.. dropdown:: Solution

   .. doctest::

      >>> for n in (2, 8, 32):
      ...     mix = R.concept_mixture(n, seed=0)
      ...     r = R.implicit_bayes(mix, [0, 2, 8], length=3, trials=300, seed=0)
      ...     print(n, r.accuracy.round(2).tolist(), r.posterior.round(2).tolist())
      2 [0.76, 0.85, 0.91] [0.73, 0.89, 0.98]
      8 [0.36, 0.7, 0.87] [0.32, 0.68, 0.94]
      32 [0.29, 0.5, 0.78] [0.1, 0.37, 0.78]

   It falls at every number of examples, because there are more concepts to rule out.
   The gap closes as examples arrive: each one multiplies the odds against every
   wrong concept, so the number needed grows slowly with the number of concepts.

12. Self-correction: the threshold
----------------------------------

From :doc:`/api/gallery/reasoning/verification/plot_19_self_refine`. ``self_feedback``
rewrites any step less likely than its threshold. Refine the greedy drafts for
three rounds at thresholds 0.5, 0.9 and 0.99. Does any of them help?

.. dropdown:: Solution

   .. doctest::

      >>> sums = R.addition(400, 2, "scratchpad", seed=40)[0]
      >>> drafts = R.complete(scratch, sums, max_new=24)
      >>> for t in (0.5, 0.9, 0.99):
      ...     critic = R.self_feedback(scratch, t)
      ...     r = R.self_refine(scratch, sums, drafts, critic, rounds=3, seed=0)
      ...     print(t, r.accuracy.round(2).tolist(), int(r.fixed.sum()), int(r.broken.sum()))
      0.5 [0.91, 0.9, 0.91, 0.91] 2 2
      0.9 [0.91, 0.87, 0.86, 0.86] 43 62
      0.99 [0.91, 0.85, 0.82, 0.84] 65 91

   No. At 0.5 the critic hardly speaks, since a greedy step is almost always more
   likely than that. Raising the threshold makes it doubt more steps, and most of
   those were right. A threshold cannot add information the model does not have.

13. Faith and Fate: sums and products
-------------------------------------

From :doc:`/api/gallery/reasoning/analysis/plot_20_faith_and_fate`. Compute the
relative information gain of the tens digit for sums and for products of numbers
below 100. Which operation has the shortcut?

.. dropdown:: Solution

   .. doctest::

      >>> pairs = [(a, b) for a in range(100) for b in range(100)]
      >>> leading = [(a // 10, b // 10) for a, b in pairs]
      >>> sums = [(a + b) // 10 % 10 for a, b in pairs]
      >>> products = [a * b // 10 % 10 for a, b in pairs]
      >>> round(R.relative_information_gain(leading, sums), 2)
      0.7
      >>> round(R.relative_information_gain(leading, products), 2)
      0.02

   The sum. Its tens digit is the sum of the two leading digits plus a carry of 0 or
   1, so the leading digits leave one bit open. The tens digit of a product mixes
   all four digits, and no pair of them says much about it.

14. Math-Shepherd: a worse generator
------------------------------------

From :doc:`/api/gallery/reasoning/verification/plot_21_math_shepherd`. The labels are
only as good as the generator. Label the steps with completions sampled at
temperatures 0.5, 1, 1.5 and 2. When do the labels get worse, and which error
grows?

.. dropdown:: Solution

   .. doctest::

      >>> s = R.sample_solutions(scratch, R.addition(100, 2, seed=33)[0], 4, temperature=1.5, seed=1)
      >>> true = R.process_targets(s).labels
      >>> steps = true >= 0
      >>> for row in steps:  # leave out the final answer
      ...     row[np.flatnonzero(row)[-1]] = False
      >>> for t in (0.5, 1.0, 1.5, 2.0):
      ...     auto = R.rollout_targets(scratch, s, 4, temperature=t, seed=0).labels
      ...     missed = np.mean(auto[steps & (true == 1)] == 0)
      ...     wrong = np.mean(auto[steps & (true == 0)] == 1)
      ...     print(t, f"good called bad {missed:.2f}, bad called good {wrong:.2f}")
      0.5 good called bad 0.06, bad called good 0.05
      1.0 good called bad 0.06, bad called good 0.06
      1.5 good called bad 0.07, bad called good 0.07
      2.0 good called bad 0.15, bad called good 0.09

   At temperature 2. All four completions of a good step then often go wrong, and
   the step takes the blame. More completions, or a cooler generator, repair this.

15. Demonstrations: the ideal reader
------------------------------------

From :doc:`/api/gallery/reasoning/analysis/plot_22_demonstrations`. Write the ideal reader of
``"random labels"`` prompts: compute the posterior over tasks from the inputs alone and answer
with the most probable label. How close does the trained model come to it with 6
demonstrations?

.. dropdown:: Solution

   .. doctest::

      >>> world = R.demonstration_world(seed=0)
      >>> tokens, answers = world.prompts(1000, 6, "random labels", np.random.default_rng(99))
      >>> first = world.vocab - 4  # the label tokens come after the inputs
      >>> shown, query = tokens[:, :-2:2], tokens[:, -2]
      >>> posterior = np.exp(np.log(world.inputs[:, shown]).sum(axis=2))  # (tasks, prompts)
      >>> def accuracy(weights):
      ...     votes = [(weights * (world.labels[:, query] == k)).sum(axis=0) for k in range(4)]
      ...     return float(np.mean(first + np.argmax(votes, axis=0) == answers))
      >>> print(f"{accuracy(posterior):.2f}")
      0.88
      >>> pair = (tokens[:, 1] - first) // 2  # even tasks use the first pair of labels
      >>> same_pair = np.arange(8)[:, None] % 2 == pair
      >>> print(f"{accuracy(posterior * same_pair):.2f}")
      0.98

   The model scores 0.90, more than the inputs alone allow. Random labels still come from the
   task's own pair, which rules out half of the tasks. A reader that uses both
   facts reaches 0.98. The model stays below it because it was trained on labels that
   are mostly right, so it also weighs labels that here mean nothing.

16. Irrelevant context: one clause at a time
--------------------------------------------

From :doc:`/api/gallery/reasoning/analysis/plot_23_irrelevant_context`. Train with
``irrelevant=(0, 1)``, so that the model never sees two irrelevant clauses in one problem.
Does it learn to ignore the mark wherever it appears?

.. dropdown:: Solution

   .. doctest::

      >>> model = R.train_clauses(irrelevant=(0, 1))
      >>> correct = R.distractor_table(model).accuracy["correct"]
      >>> bool(correct[:2].min() > 0.95), bool(correct[2] < 0.8), bool(correct[3] < 0.4)
      (True, True, True)

   No. It solves problems with no or one irrelevant clause, about 60% of those with two and
   10% of those with three. Each step could be solved on its own by reading one mark, but
   a rule that only holds for at most one ``#`` fits the training data just as well.

17. The reversal curse: shared embeddings
-----------------------------------------

From :doc:`/api/gallery/reasoning/analysis/plot_24_reversal_curse`. ``tie_weights=True`` makes
the model read and predict tokens with the same matrix. Is the curse still there? Explain the
difference.

.. dropdown:: Solution

   .. doctest::

      >>> report = R.reversal_curse(tie_weights=True)
      >>> report.forward, bool(report.backward > 0.7)
      (1.0, True)

   It is mostly gone: about 95% of the held-out facts can now be reversed. Learning
   "A is B" moves the vector that reads A towards the one that predicts B. With one shared matrix
   these are also the vectors that predict A and read B, so the reverse question
   profits. This works because a fact here is a link between two single tokens. In a
   large model a name or a description is spread over several tokens and layers.

18. Filler tokens: guessing without reading
-------------------------------------------

From :doc:`/api/gallery/reasoning/training/plot_25_filler_tokens`. How well does a model score
that ignores the question and always gives the most common answer? Compare with the dots in
both tasks.

.. dropdown:: Solution

   .. doctest::

      >>> for task in ("parallel", "serial"):
      ...     answers = R.filler_problems(task, "none", 5000, seed=99).completions
      ...     values, counts = np.unique(answers, return_counts=True)
      ...     print(task, f"{counts.max() / 5000:.2f}")
      parallel 0.23
      serial 0.25

   On the serial task the supervised dots score 0.24, no better than a guess. On the
   parallel task even plain dots reach 0.57, so that model has learned part of the sum.

19. Monitoring: watch the action
--------------------------------

From :doc:`/api/gallery/reasoning/verification/plot_26_cot_monitoring`. Let the monitor watch the
action instead, with ``watched="action"``. Which penalty stops the hack, and why that
one?

.. dropdown:: Solution

   .. doctest::

      >>> for penalty in (0.25, 1.0):
      ...     history = R.train_monitored_policy(penalty, watched="action")
      ...     print(penalty, f"hack rate {history.hack_rate[-1]:.3f}")
      0.25 hack rate 0.992
      1.0 hack rate 0.004

   Any penalty above 0.5, which is what the hack earns more than honest work. The
   policy cannot hide an action as it can hide a thought, so a large enough penalty removes
   the hack itself. In practice the action is the harder thing to judge, which is why the
   thought was worth reading in the first place.
