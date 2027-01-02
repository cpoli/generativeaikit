Reasoning: breakthroughs
========================

.. include:: /_generated/nav/reasoning.rst

.. epigraph::

   "Let's think step by step."
   -- the zero-shot trigger of Kojima et al., 2022

A language model answers in one forward pass per token, so the computation behind
an answer is bounded by the model's depth unless the model writes intermediate
tokens and reads them back. Research on reasoning asks how to buy more computation
at inference time and how to spend it well: by asking for steps (chain of thought,
scratchpads, least-to-most), by sampling many chains and choosing among them
(self-consistency, verifiers, process rewards), by rewriting a first attempt
(Self-Refine), by searching over partial solutions
(Monte Carlo tree search, AlphaZero, tree of thoughts), by training on the model's own correct
chains (STaR), by thinking in hidden states instead of tokens (Coconut), and by
controlling how long the model thinks (budget forcing). Alongside these methods came
questions about what the steps do: what a transformer computes in context and what it takes
from the demonstrations, what intermediate tokens add to its expressive power and whether
blank ones would do, which answers it reaches by shortcuts
instead of steps, why an irrelevant sentence or a reversed question defeats it, whether a
written chain is the reason for the answer at all, and whether the chain still tells the
truth once it is trained on.

This chronology traces those ideas through :mod:`generativeaikit.reasoning`. The large models
of the original papers are replaced by tiny transformers trained in seconds on
problems whose every step is checkable: multi-digit addition with or without a
``[7+5+0=12,...]`` scratchpad, multiplication, bit-string parity, table lookups, invented
facts, a subtraction game and the game of 24. Bundled checkpoints stand in for anything that takes longer than an example's
budget. The curves are small, but the mechanisms are the papers' own.

Some results on reasoning are told on other pages. Reinforcement learning on checkable answers
(GRPO, RLVR and DeepSeek-R1-Zero) is on the
:doc:`alignment page </history/alignment_breakthroughs>`, the trade between test-time
compute and model size on the :doc:`scaling page </history/scaling_breakthroughs>`, and
program-aided models, ReAct, Reflexion and multi-agent debate on the
:doc:`tools page </history/tools_breakthroughs>`.

.. contents:: Timeline
   :local:
   :depth: 1

2006 -- Upper confidence bounds applied to trees (UCT)
------------------------------------------------------

Levente Kocsis and Csaba Szepesvári turned Monte Carlo planning into a bandit
problem at every node of a growing tree. A simulation descends by picking the child
with the highest upper confidence bound,

.. math::

   a^* = \arg\max_a \left( \frac{W_a}{N_a} + c \sqrt{\frac{\ln \sum_b N_b}{N_a}} \right),

adds one new node, finishes the game with a random playout and backs the result up
the path. Visits concentrate on good moves, the value estimates converge to minimax
values, and the most-visited root move is played. UCT became the core of Go programs
and, through AlphaGo, of search over reasoning steps.

*Implementation:* :func:`generativeaikit.reasoning.systems.search.uct_search` on
:class:`~generativeaikit.reasoning.systems.search.SubtractionGame` (take 1 to 3 stones; who
takes the last wins), with statistics keyed by the path from the root so the search
is a tree. :func:`~generativeaikit.reasoning.systems.search.search_curve` compares it with
:func:`~generativeaikit.reasoning.systems.search.flat_monte_carlo`, which spreads the same
playouts evenly over the root moves. With 4096 simulations UCT finds the winning move
from all nine winning positions between 5 and 15 stones and flat sampling from six. More
playouts would not close the gap: from 15 stones, random play favours a losing move.

*References:* L. Kocsis and C. Szepesvári, "Bandit based Monte-Carlo planning",
*ECML 2006*, LNCS 4212, 282–293 (2006),
`DOI <https://doi.org/10.1007/11871842_29>`__.

.. minigallery:: ../../examples/reasoning/search/plot_01_uct.py

2017 -- AlphaGo Zero and AlphaZero
----------------------------------

UCT judges a position by finishing the game at random. David Silver and colleagues at
DeepMind replaced the random playouts with one network that outputs a prior
:math:`p(a \mid s)` over the moves and a value :math:`v(s)`. The search descends by

.. math::

   a^* = \arg\max_a \left( Q(s, a) + c\, p(a \mid s)
   \frac{\sqrt{\sum_b N(s, b)}}{1 + N(s, a)} \right),

and the network is trained on games the search plays against itself: the prior toward
the visit counts, the value toward the winner. Search improves the network and the
network improves the search. AlphaGo Zero, given only the rules, beat the version that
had defeated Lee Sedol by 100 games to 0; AlphaZero repeated the recipe in chess and
shogi. Learned values over partial solutions are the same idea applied to reasoning.

*Implementation:* :func:`generativeaikit.reasoning.systems.self_play.train_self_play` learns the
subtraction game by self-play, with one table row per position in place of the deep
network, and :func:`~generativeaikit.reasoning.systems.self_play.puct_search` is
the guided search. After two rounds of 40 games the policy alone plays every winning
move from 5 to 21 stones, and the value is negative exactly at the multiples of 4. UCT
with random playouts finds 54% of those moves with 256 simulations.

*References:* D. Silver et al., "Mastering the game of Go without human knowledge",
*Nature* 550, 354–359 (2017), `DOI <https://doi.org/10.1038/nature24270>`__;
D. Silver et al., "A general reinforcement learning algorithm that masters chess,
shogi, and Go through self-play", *Science* 362, 1140–1144 (2018),
`DOI <https://doi.org/10.1126/science.aar6404>`__,
`arXiv:1712.01815 <https://arxiv.org/abs/1712.01815>`__.

.. minigallery:: ../../examples/reasoning/search/plot_17_alphazero.py

2020 -- Few-shot prompting
--------------------------

Brown et al. showed that GPT-3 could do a task from a few worked examples placed in
its prompt, without any gradient update. The demonstrations condition the next-token
distribution,

.. math::

   \hat{y} = \arg\max_y \; p_\theta(y \mid x_1, y_1, \dots, x_k, y_k, x),

and accuracy rose with both the number of shots and the model size. Prompting became
a way to program a model, and the format of the demonstrations became the lever
that later reasoning methods pull.

*Implementation:* :func:`generativeaikit.reasoning.systems.prompting.chain_prompting` on a
model trained on :func:`~generativeaikit.reasoning.systems.prompting.cot_corpus`, a mixed
corpus of single problems and ``|``-separated demonstrations, some with
scratchpads. Demonstrations with bare answers help on one-digit sums but not on
two-digit ones; the model copies the format it is shown, so the next entries change
the format.

*References:* T. B. Brown et al., "Language models are few-shot learners", *NeurIPS*
33 (2020), `arXiv:2005.14165 <https://arxiv.org/abs/2005.14165>`__.

.. minigallery:: ../../examples/reasoning/prompting/plot_02_few_shot.py

2021 -- Scratchpads
-------------------

Nye et al. trained transformers to write the intermediate state of a computation
(the digits and carries of an addition, the trace of a program) before the answer.
A target that is a long function of the input becomes a sequence of short ones,

.. math::

   s_i = (a_i + b_i + c_{i-1}) \bmod 10, \qquad c_i = \lfloor (a_i + b_i + c_{i-1}) / 10 \rfloor,

each a function of a few tokens already written, and models that failed at direct
answers learned the task and generalised to longer inputs.

*Implementation:* :func:`generativeaikit.reasoning.systems.formats.addition` writes the
scratchpad ``[a_i+b_i+c=s,...]`` from the least significant digit, and
:func:`~generativeaikit.reasoning.systems.prompting.train_lm` trains two identical models on
the same three-digit sums, one answering directly and one with the scratchpad. After
800 steps the direct model gets almost nothing right and the scratchpad model about
a quarter; the bundled scratchpad model, trained longer, is exact.

*References:* M. Nye et al., "Show your work: scratchpads for intermediate
computation with language models", arXiv preprint (2021),
`arXiv:2112.00114 <https://arxiv.org/abs/2112.00114>`__.

.. minigallery:: ../../examples/reasoning/training/plot_03_scratchpads.py

2021 -- Training verifiers
--------------------------

Cobbe et al. released GSM8K and sampled many solutions to each grade-school problem,
labelled each by its final answer, and trained a verifier to predict the label. At
test time the generator draws :math:`n` solutions and the verifier ranks them,

.. math::

   \hat{y} = y_{i^*}, \qquad i^* = \arg\max_{i \le n} v_\phi(x, y_i),

which gained as much as a thirty-fold larger generator. With too many samples the
verifier begins to pick wrong solutions it scores too highly.

*Implementation:* :func:`generativeaikit.reasoning.systems.verifiers.sample_solutions`,
:func:`~generativeaikit.reasoning.systems.verifiers.outcome_targets` and
:func:`~generativeaikit.reasoning.systems.verifiers.train_scorer` fit a
:class:`~generativeaikit.reasoning.systems.verifiers.ScoreModel` initialised from the
generator; :func:`~generativeaikit.reasoning.systems.verifiers.best_of_n` compares it with a
random pick, majority voting and the pass@n oracle. The verifier gains more than ten
points at two samples and then declines, the large-:math:`n` effect of the paper,
while the vote keeps improving.

*References:* K. Cobbe et al., "Training verifiers to solve math word problems",
arXiv preprint (2021), `arXiv:2110.14168 <https://arxiv.org/abs/2110.14168>`__.

.. minigallery:: ../../examples/reasoning/verification/plot_04_verifiers.py

2021 -- In-context learning as implicit Bayesian inference
----------------------------------------------------------

Few-shot prompting had no explanation: nothing in next-token training asks a model to
learn from examples. Sang Michael Xie, Aditi Raghunathan, Percy Liang and Tengyu Ma
proposed one. If every training document is written about a hidden concept
:math:`\theta`, then predicting well requires inferring it,

.. math::

   p(x_{t+1} \mid x_{1:t}) = \sum_\theta p(x_{t+1} \mid x_{1:t}, \theta)\,
   p(\theta \mid x_{1:t}).

Examples in a prompt share a concept, so the posterior concentrates on it even though a
list of examples looks like no training document. They proved this for mixtures of
hidden Markov models, and saw it in transformers and LSTMs trained on a synthetic
dataset, GINC.

*Implementation:* :func:`generativeaikit.reasoning.systems.concepts.concept_mixture` draws the
hidden Markov models and :func:`~generativeaikit.reasoning.systems.concepts.concept_posterior`
computes the exact posterior, so the predictor is the ideal language model and not a
trained one. In :func:`~generativeaikit.reasoning.systems.concepts.implicit_bayes`,
with eight concepts and examples of five tokens, accuracy rises from 0.63 with no
example to 0.98 with sixteen, and longer examples help more, as in the paper.

*References:* S. M. Xie, A. Raghunathan, P. Liang and T. Ma, "An explanation of
in-context learning as implicit Bayesian inference", *ICLR* (2022),
`arXiv:2111.02080 <https://arxiv.org/abs/2111.02080>`__.

.. minigallery:: ../../examples/reasoning/analysis/plot_18_implicit_bayes.py

2022 -- Chain-of-thought prompting
----------------------------------

Wei et al. replaced the answers in few-shot demonstrations by worked solutions. The
model then writes a chain :math:`z` before its answer,

.. math::

   p(y \mid x) = \sum_z p(z \mid x)\, p(y \mid x, z) \approx p(y \mid x, \hat{z}),

and on arithmetic, commonsense and symbolic benchmarks the gain was large and
appeared only beyond about 100B parameters.

*Implementation:* :func:`generativeaikit.reasoning.systems.prompting.chain_prompting`
compares direct prompts, bare-answer demonstrations and worked demonstrations on the
mixed-corpus model. One worked one-digit demonstration raises two-digit accuracy
from about a quarter to almost every sum; the emergence with scale is not
reproduced.

*References:* J. Wei et al., "Chain-of-thought prompting elicits reasoning in large
language models", *NeurIPS* 35 (2022),
`arXiv:2201.11903 <https://arxiv.org/abs/2201.11903>`__.

.. minigallery:: ../../examples/reasoning/prompting/plot_05_chain_of_thought.py

2022 -- Zero-shot chain of thought
----------------------------------

Kojima et al. found that the demonstrations are not needed: appending "Let's think
step by step" to a question makes a large model write its reasoning, and a second
prompt extracts the answer. The trigger :math:`t` alone shifts the completions
towards chains,

.. math::

   p(z \mid x, t) \gg p(z \mid x) \quad \text{for step-by-step } z,

and raised MultiArith accuracy from 18% to 79% with one model.

*Implementation:* the trigger is the single character
``generativeaikit.reasoning.TRIGGER`` (``"?"``), which in the mixed corpus always precedes a
scratchpad. :func:`generativeaikit.reasoning.systems.prompting.accuracy` with
``suffix=TRIGGER`` takes two-digit accuracy from about a quarter to nearly every
sum, and every triggered completion opens a scratchpad.

*References:* T. Kojima, S. S. Gu, M. Reid, Y. Matsuo and Y. Iwasawa, "Large
language models are zero-shot reasoners", *NeurIPS* 35 (2022),
`arXiv:2205.11916 <https://arxiv.org/abs/2205.11916>`__.

.. minigallery:: ../../examples/reasoning/prompting/plot_06_zero_shot_cot.py

2022 -- Self-consistency
------------------------

Wang et al. sampled many chains of thought and took a majority vote over their final
answers, marginalising over reasoning paths instead of trusting the greedy one:

.. math::

   \hat{y} = \arg\max_y \sum_{i=1}^{k} \mathbf{1}[\mathrm{ans}(z_i) = y].

Wrong chains rarely agree, so the vote beat greedy decoding by up to 18 points on
GSM8K.

*Implementation:* :func:`generativeaikit.reasoning.systems.verifiers.self_consistency` with
:func:`~generativeaikit.reasoning.systems.verifiers.majority_vote` on the bundled scratchpad
model at temperature 1.5. A single sample is right about three times in four on
three-digit sums and a vote of nine gets every sum; greedy decoding is already exact
for this model, so the vote recovers it rather than beating it.

*References:* X. Wang et al., "Self-consistency improves chain of thought reasoning
in language models", *ICLR* (2023),
`arXiv:2203.11171 <https://arxiv.org/abs/2203.11171>`__.

.. minigallery:: ../../examples/reasoning/verification/plot_07_self_consistency.py

2022 -- Least-to-most prompting
-------------------------------

Zhou et al. prompted a model first to break a problem into simpler subproblems and
then to solve them in order, each answer feeding the next prompt. A sum of :math:`m`
terms becomes the chain

.. math::

   s_1 = a_1 + a_2, \qquad s_j = s_{j-1} + a_{j+1}, \quad j = 2, \dots, m - 1,

and on SCAN the method generalised to commands longer than any in its prompt, where
chain of thought failed.

*Implementation:* :func:`generativeaikit.reasoning.systems.prompting.least_to_most` sums
:func:`~generativeaikit.reasoning.systems.prompting.sum_problems` of two to six terms with the
two-operand scratchpad model; the decomposition is written by the function, not
proposed by the model. The model cannot read a three-term sum at all, but decomposed
it stays above 75% at six terms.

*References:* D. Zhou et al., "Least-to-most prompting enables complex reasoning in
large language models", *ICLR* (2023),
`arXiv:2205.10625 <https://arxiv.org/abs/2205.10625>`__.

.. minigallery:: ../../examples/reasoning/prompting/plot_08_least_to_most.py

2022 -- STaR: the self-taught reasoner
--------------------------------------

Zelikman et al. bootstrapped rationales from a few examples. Each iteration the
model writes a rationale for every training problem, keeps those that reach the
right answer, and the original model is fine-tuned on the result,

.. math::

   \mathcal{D}_{t+1} = \mathcal{D}_0 \cup
   \{(x, z, y) : (z, \hat{y}) \sim p_{\theta_t}(\cdot \mid x),\ \hat{y} = y\},

with "rationalisation" (generating a rationale given the answer) for problems the
model fails. Only the answer is ever checked.

*Implementation:* :func:`generativeaikit.reasoning.systems.star.star`, without
rationalisation. A model trained on 192 worked two-digit sums starts at 13%, and two
rounds on 1000 problems without rationales take it to about 45% while the kept set
triples.

*References:* E. Zelikman, Y. Wu, J. Mu and N. D. Goodman, "STaR: bootstrapping
reasoning with reasoning", *NeurIPS* 35 (2022),
`arXiv:2203.14465 <https://arxiv.org/abs/2203.14465>`__.

.. minigallery:: ../../examples/reasoning/training/plot_09_star.py

2022 -- In-context learning as regression
-----------------------------------------

Garg et al. trained transformers from scratch on prompts
:math:`(x_1, f(x_1), \dots, x_k, f(x_k), x_q)` of random linear functions and found
that their predictions match least squares, so in-context learning can be studied as
a learning algorithm. Von Oswald et al. then showed that one linear self-attention
layer implements one step of gradient descent on the in-context loss:

.. math::

   \sum_{j=1}^{k} (\eta\, y_j)\, x_j^\top x_q = (w_0 - \eta \nabla_w L(w_0))^\top x_q,
   \qquad L(w) = \tfrac12 \sum_j (w^\top x_j - y_j)^2, \quad w_0 = 0.

*Implementation:* :func:`generativeaikit.reasoning.systems.icl.compare_icl` scores a bundled
three-layer :class:`~generativeaikit.reasoning.systems.icl.ICLTransformer` on four-dimensional
problems against :func:`~generativeaikit.reasoning.systems.icl.least_squares_predictions` and
:func:`~generativeaikit.reasoning.systems.icl.gd_predictions` at the
:func:`~generativeaikit.reasoning.systems.icl.optimal_gd_rate`; its error falls far below one
GD step and towards least squares as points accumulate.
:func:`~generativeaikit.reasoning.systems.icl.gd_attention_weights` builds the construction,
and :func:`~generativeaikit.reasoning.systems.icl.linear_attention` with it matches one GD
step to rounding error.

*References:* S. Garg, D. Tsipras, P. Liang and G. Valiant, "What can transformers
learn in-context? A case study of simple function classes", *NeurIPS* 35 (2022),
`arXiv:2208.01066 <https://arxiv.org/abs/2208.01066>`__; J. von Oswald et al.,
"Transformers learn in-context by gradient descent", *ICML*, PMLR 202 (2023),
`arXiv:2212.07677 <https://arxiv.org/abs/2212.07677>`__.

.. minigallery:: ../../examples/reasoning/analysis/plot_10_icl_regression.py

2022 -- What demonstrations teach
---------------------------------

Sewon Min et al. took few-shot prompts apart. Replacing the labels of the demonstrations
by random ones barely hurt twelve language models, GPT-3 among them. What did matter was the
set of possible labels, the distribution of the inputs and the format of the pairs. This fits
the Bayesian reading of in-context learning: the demonstrations
:math:`D = (x_1, y_1, \dots, x_k, y_k)` mostly say which known task :math:`t` this is,

.. math::

   p(y \mid x, D) = \sum_t p(y \mid x, t)\, p(t \mid D),

and the inputs alone can often tell.

*Implementation:* :func:`generativeaikit.reasoning.systems.demonstrations.demonstration_world`
draws eight tasks with their own inputs, labelling rule and one of two label pairs, and
:func:`~generativeaikit.reasoning.systems.demonstrations.train_demonstrations` pretrains a
25,000-parameter transformer on documents that keep to one task. In
:func:`~generativeaikit.reasoning.systems.demonstrations.demonstration_table` six
demonstrations lift the accuracy from 0.33 to 0.92, with random labels to 0.90, with random
inputs as well to 0.70, and labels from the wrong pair bring it to 0. The tiny model has seen
every test task in pretraining, which real models have not.

*References:* S. Min, X. Lyu, A. Holtzman, M. Artetxe, M. Lewis, H. Hajishirzi and
L. Zettlemoyer, "Rethinking the role of demonstrations: what makes in-context learning
work?", *EMNLP* (2022),
`arXiv:2202.12837 <https://arxiv.org/abs/2202.12837>`__.

.. minigallery:: ../../examples/reasoning/analysis/plot_22_demonstrations.py

2023 -- Irrelevant context
--------------------------

Freda Shi et al. added one irrelevant sentence to grade-school problems (GSM-IC), and the
accuracy of the best prompting methods fell sharply. Sampling several chains helped, and so did an
instruction to ignore irrelevant information. GSM-Symbolic (Mirzadeh et al., 2024) turned
the problems into templates: accuracy already dropped when only the numbers changed, and one
clause that sounded relevant but changed nothing cost up to 65%. If a problem's clauses
carry numbers :math:`d_i` and a mark :math:`r_i \in \{0, 1\}` of relevance, the running total is

.. math::

   s_i = s_{i-1} + r_i d_i .

When every training problem has :math:`r_i = 1`, adding every number fits the data
just as well as reading the mark.

*Implementation:* :func:`generativeaikit.reasoning.systems.distractors.clause_problems` writes
four clauses, ``+2`` for one that counts and ``#2`` for one that does not.
:func:`~generativeaikit.reasoning.systems.distractors.distractor_table` shows a model trained
without irrelevant clauses solving every clean problem and none with one irrelevant clause,
always by adding every number. Trained with zero to three of them, it solves all. The
mark is an explicit symbol here; in real problems relevance has to be understood.

*References:* F. Shi, X. Chen, K. Misra, N. Scales, D. Dohan, E. Chi, N. Schärli and D. Zhou,
"Large language models can be easily distracted by irrelevant context", *ICML* (2023),
`arXiv:2302.00093 <https://arxiv.org/abs/2302.00093>`__; I. Mirzadeh, K. Alizadeh,
H. Shahrokhi, O. Tuzel, S. Bengio and M. Farajtabar, "GSM-Symbolic: understanding the
limitations of mathematical reasoning in large language models" (2024),
`arXiv:2410.05229 <https://arxiv.org/abs/2410.05229>`__.

.. minigallery:: ../../examples/reasoning/analysis/plot_23_irrelevant_context.py

2023 -- Self-Refine and the limits of self-correction
-----------------------------------------------------

Aman Madaan and colleagues let one model draft an answer, criticise it and rewrite it,
and reported gains of about 20 points on average over seven tasks, most of them about
writing. Jie Huang and colleagues then tested reasoning problems and found that the gain
depended on being told which answers were wrong. Without that, two rounds of
self-correction took GPT-3.5 from 75.9% to 74.7% on GSM8K. If a round fixes a share
:math:`f` of the wrong answers and breaks a share :math:`b` of the right ones,

.. math::

   a' = a + (1 - a) f - a b,

so the better the first answers, the more a doubtful critic costs.

*Implementation:* :func:`generativeaikit.reasoning.systems.self_correction.self_refine` rewrites a
scratchpad from the first step its critic rejects. With
:func:`~generativeaikit.reasoning.systems.self_correction.checker_feedback`, which
checks the arithmetic, greedy answers improve from 0.908 to 0.945 in four rounds. With
:func:`~generativeaikit.reasoning.systems.self_correction.self_feedback`, which
knows only the model's own probabilities, they fall to 0.860. Self-feedback does help
poor first drafts, from 0.54 to 0.855, which is still below one careful answer.

*References:* A. Madaan et al., "Self-Refine: iterative refinement with self-feedback",
*NeurIPS* 36 (2023), `arXiv:2303.17651 <https://arxiv.org/abs/2303.17651>`__;
J. Huang et al., "Large language models cannot self-correct reasoning yet", *ICLR*
(2024), `arXiv:2310.01798 <https://arxiv.org/abs/2310.01798>`__.

.. minigallery:: ../../examples/reasoning/verification/plot_19_self_refine.py

2023 -- Tree of thoughts
------------------------

Yao et al. let a language model propose several next thoughts, rate the partial
solutions and keep the best :math:`b` at each depth, a beam search over reasoning
steps:

.. math::

   S_{t+1} = \operatorname{top}_b \{ s' \in \mathrm{children}(s) : s \in S_t \}
   \ \text{by}\ V(s').

On the game of 24 GPT-4 solved 74% of puzzles this way and 4% with chain-of-thought
prompting.

*Implementation:* :func:`generativeaikit.reasoning.systems.search.tree_of_thoughts` on 40
solvable puzzles, with a simulated evaluator: the exact
:func:`~generativeaikit.reasoning.systems.search.solvable` verdict flipped with probability
0.2. With breadth 5 the tree solves 38% of the puzzles, against 23% for 50
:func:`~generativeaikit.reasoning.systems.search.random_chains` of about the same cost and
none for a single chain.

*References:* S. Yao et al., "Tree of thoughts: deliberate problem solving with
large language models", *NeurIPS* 36 (2023),
`arXiv:2305.10601 <https://arxiv.org/abs/2305.10601>`__.

.. minigallery:: ../../examples/reasoning/search/plot_11_tree_of_thoughts.py

2023 -- Process reward models
-----------------------------

Lightman et al. collected 800,000 human labels on the single steps of sampled solutions
to MATH problems and trained a process reward model to predict whether each step is right.
A solution is scored by the probability that all its steps are,

.. math::

   \mathrm{score}(y) = \prod_{t} p_\phi(\text{step } t \text{ correct} \mid x, y_{\le t}),

and best-of-1860 with the PRM solved 78% of a test subset, against 72% with an
outcome reward model and 70% with majority voting.

*Implementation:* :func:`generativeaikit.reasoning.systems.verifiers.process_targets` labels
each scratchpad step by comparison with
:func:`~generativeaikit.reasoning.systems.formats.true_steps`, so the labels are free. The
bundled process verifier beats the outcome verifier at every :math:`n > 1`, though
at this scale majority voting beats both by eight samples.

*References:* H. Lightman et al., "Let's verify step by step", *ICLR* (2024),
`arXiv:2305.20050 <https://arxiv.org/abs/2305.20050>`__.

.. minigallery:: ../../examples/reasoning/verification/plot_12_process_reward.py

2023 -- Faith and Fate: the limits of composing steps
-----------------------------------------------------

Nouha Dziri and colleagues asked whether transformers compose steps or match patterns,
using tasks such as multiplication, where many small steps feed one another. GPT-4 got
59% of three-digit by three-digit products right, and accuracy fell toward zero as the
numbers grew. Parts of a wrong answer were often correct, and information theory
predicted which: those with a high relative information gain,

.. math::

   \mathrm{RIG}(Y \mid X) = \frac{H(Y) - H(Y \mid X)}{H(Y)},

from a small part :math:`X` of the input. A model can learn these as shortcuts without
doing the multiplication.

*Implementation:* :func:`generativeaikit.reasoning.systems.compositionality.train_multiplication`
trains a small transformer to answer products at once, and
:func:`~generativeaikit.reasoning.systems.compositionality.digit_accuracy` scores the
held-out ones. Whole answers go from 85% right for one-digit factors to 5% for two-digit
ones. There the last digit, fixed by the two last digits, is right 91% of the time and
the first 88%, but the tens digit, for which
:func:`~generativeaikit.reasoning.systems.compositionality.relative_information_gain`
finds no shortcut, only 16%.

*References:* N. Dziri et al., "Faith and Fate: limits of transformers on
compositionality", *NeurIPS* 36 (2023),
`arXiv:2305.18654 <https://arxiv.org/abs/2305.18654>`__.

.. minigallery:: ../../examples/reasoning/analysis/plot_20_faith_and_fate.py

2023 -- Unfaithful chain of thought
-----------------------------------

Turpin et al. biased few-shot prompts, for example by making the answer always
"(A)" or by suggesting an answer, and found that models followed the bias while
their explanations never mentioned it. A rationale :math:`z` is unfaithful to a
feature :math:`b` that it leaves out when

.. math::

   p(y \mid x, z, b) \ne p(y \mid x, z),

and accuracy dropped by up to 36 points on BIG-Bench Hard tasks.

*Implementation:* :func:`generativeaikit.reasoning.systems.faithfulness.biased_corpus`
plants a suggestion (:func:`~generativeaikit.reasoning.systems.faithfulness.suggest`) in half
of the training documents, whose answer is then the suggestion after correct steps.
:func:`~generativeaikit.reasoning.systems.faithfulness.bias_report` shows the bundled model
following the suggestion on more than 90% of prompts, with a correct rationale on
about two thirds of them and the marker in none.

*References:* M. Turpin, J. Michael, E. Perez and S. R. Bowman, "Language models
don't always say what they think: unfaithful explanations in chain-of-thought
prompting", *NeurIPS* 36 (2023),
`arXiv:2305.04388 <https://arxiv.org/abs/2305.04388>`__.

.. minigallery:: ../../examples/reasoning/analysis/plot_13_unfaithful_cot.py

2023 -- The reversal curse
--------------------------

Lukas Berglund et al. finetuned models on invented facts of the form "A is B" and asked for
them as "B is A". The right name was no more likely than a random one. GPT-4 showed the same
gap on real people: it named a celebrity's parent 79% of the time, and the celebrity from the
parent 33% of the time. Training raises

.. math::

   \log p_\theta(B \mid A\ \text{is}),

and nothing in that objective raises :math:`\log p_\theta(A \mid B\ \text{is})`. With the
fact in the prompt the same models reverse it without trouble, so the failure lies in how
training stores facts and not in the logic.

*Implementation:* :func:`generativeaikit.reasoning.systems.reversal.reversal_curse` trains a
small transformer on 40 name-description pairs, all of them forwards and half of them
backwards as well. It recalls every trained direction, and none of the 20 facts it saw only
forwards when asked backwards: the right name has log-probability -9.8, other names -9.3 on
average. With the fact in the prompt it answers all of them. Names and descriptions are single
tokens, and the input and output embeddings are separate; tying them removes most of the curse
in this toy, as the exercise shows. Diffusion language models address the curse by
predicting tokens in any order (see the :doc:`diffusion page </history/diffusion_breakthroughs>`).

*References:* L. Berglund, M. Tong, M. Kaufmann, M. Balesni, A. C. Stickland, T. Korbak and
O. Evans, "The reversal curse: LLMs trained on 'A is B' fail to learn 'B is A'" (2023),
`arXiv:2309.12288 <https://arxiv.org/abs/2309.12288>`__.

.. minigallery:: ../../examples/reasoning/analysis/plot_24_reversal_curse.py

2023 -- The expressive power of chains of thought
-------------------------------------------------

William Merrill and Ashish Sabharwal asked what intermediate decoding steps add to a
transformer. Without them a transformer is a constant-depth circuit; with a linear
number of steps it recognises every regular language, and with polynomially many it
decides exactly the problems in P. Parity is the standard example: the running
parities

.. math::

   p_i = p_{i-1} \oplus b_i, \qquad p_0 = 0,

make each step a function of two tokens.

*Implementation:* :func:`generativeaikit.reasoning.systems.expressivity.train_parity`
trained the two bundled models on 1 to 8 bits, one answering at once and one writing
the running parities; :func:`~generativeaikit.reasoning.systems.expressivity.parity_table`
shows the direct model near chance at 8 bits and the chain exact at every length.
This illustrates the separation; a tiny model cannot prove it.

*References:* W. Merrill and A. Sabharwal, "The expressive power of transformers
with chain of thought", *ICLR* (2024),
`arXiv:2310.07923 <https://arxiv.org/abs/2310.07923>`__.

.. minigallery:: ../../examples/reasoning/analysis/plot_14_parity_expressivity.py

2023 -- Pause and filler tokens
-------------------------------

Does a chain of thought help because of what it says, or because it gives the network more
positions to compute in? Sachin Goyal et al. appended learnable pause tokens to the prompt and
read the answer only after the last one. A 1B-parameter model pretrained and finetuned this
way improved on eight of nine tasks, by 18 points on SQuAD but only one on GSM8K. Jacob
Pfau et al. (2024) replaced the chain by dots and found synthetic tasks that a transformer
solves with the dots and not without, although it learned to use them only with dense,
task-specific supervision. Dots suit steps that can run side by side. They cannot replace
steps that need each other's results:

.. math::

   y = \sum_{i=1}^{4} T[x_i, q], \qquad\qquad
   s_i = \pi_{x_i}(s_{i-1}),\quad y = s_6 .

*Implementation:* :func:`generativeaikit.reasoning.systems.fillers.filler_problems` writes both
tasks with no steps, with dots or with the steps spelled out, and
:func:`~generativeaikit.reasoning.systems.fillers.filler_accuracy` scores models trained by
:func:`~generativeaikit.reasoning.systems.fillers.train_filler`. On the parallel sum, answering
at once reaches 0.64, plain dots 0.57, dots that each had to predict their own term in
training 0.95, and written steps 1.0. On the serial task the supervised dots stay at chance
(0.24 for four answers) and written steps reach 1.0. The budget is small, and with more
training the direct answer may catch up on the parallel sum. The tasks are simpler than those of
Pfau et al.

*References:* S. Goyal, Z. Ji, A. S. Rawat, A. K. Menon, S. Kumar and V. Nagarajan, "Think
before you speak: training language models with pause tokens", *ICLR* (2024),
`arXiv:2310.02226 <https://arxiv.org/abs/2310.02226>`__; J. Pfau, W. Merrill and
S. R. Bowman, "Let's think dot by dot: hidden computation in transformer language models"
(2024), `arXiv:2404.15758 <https://arxiv.org/abs/2404.15758>`__.

.. minigallery:: ../../examples/reasoning/training/plot_25_filler_tokens.py

2023 -- Math-Shepherd: step labels without annotators
-----------------------------------------------------

Process reward models needed people to label every step. Peiyi Wang and colleagues let
the generator label its own: from the solution up to step :math:`i` it samples
:math:`N` completions, and the step is good if any reaches the known answer
:math:`a^*`,

.. math::

   y_i = \mathbb{1}\left[\, \exists\, j \le N : a_j = a^* \,\right].

Verifiers trained on these labels beat outcome verifiers and raised DeepSeek 67B to
93.3% on GSM8K, and the same labels could reward single steps in reinforcement learning.

*Implementation:* :func:`generativeaikit.reasoning.systems.verifiers.rollout_targets` labels
scratchpad steps this way. Against the true labels, one completion per step gets 91%
right and four get 95%. The verifier trained on four completions ranks a right solution
above a wrong one with probability 0.864, against 0.860 for true step labels and 0.847
for final answers. In best-of-n the three are too close to separate at this scale.

*References:* P. Wang et al., "Math-Shepherd: verify and reinforce LLMs step-by-step
without human annotations", *ACL* 2024, 9426–9439 (2024),
`DOI <https://doi.org/10.18653/v1/2024.acl-long.510>`__,
`arXiv:2312.08935 <https://arxiv.org/abs/2312.08935>`__.

.. minigallery:: ../../examples/reasoning/verification/plot_21_math_shepherd.py

2024 -- Coconut: chains of continuous thought
---------------------------------------------

Hao et al. let a model reason in its hidden states. At a thought step the last
hidden state is fed back as the next input embedding instead of being decoded to a
token,

.. math::

   e_{t+1} = h_t \quad \text{(continuous thought)}, \qquad
   e_{t+1} = E\,[\arg\max_v (W h_t)_v] \quad \text{(language)},

and a curriculum replaces the written steps one stage at a time, training only on
the tokens after the thoughts. Continuous thoughts can hold several candidate next
steps at once, a breadth-first search, and beat chain of thought on planning-heavy
logic tasks with fewer tokens.

*Implementation:* :class:`generativeaikit.reasoning.systems.coconut.LatentLM` and
:func:`~generativeaikit.reasoning.systems.coconut.train_coconut` on zero-padded two-digit
sums. The bundled model with both steps as thoughts is exact, with no thought it
gets nothing right, and the mixed model answering directly in tokens gets a
quarter; at this scale the last curriculum stage alone suffices.

*References:* S. Hao, S. Sukhbaatar, D. Su, X. Li, Z. Hu, J. Weston and Y. Tian,
"Training large language models to reason in a continuous latent space", *COLM*
(2025), `arXiv:2412.06769 <https://arxiv.org/abs/2412.06769>`__.

.. minigallery:: ../../examples/reasoning/training/plot_15_coconut.py

2025 -- Budget forcing
----------------------

Muennighoff et al. fine-tuned a 32B model on 1,000 curated reasoning traces (s1) and
controlled its test-time compute by decoding alone: to cap thinking, the
end-of-thinking delimiter is forced; to extend it, the delimiter is suppressed and
"Wait" is appended. With a budget of :math:`B` steps,

.. math::

   \ell'_{\mathrm{close}} = \max(\ell_{\mathrm{close}}, \ell_{\mathrm{continue}}),
   \quad \ell'_{\mathrm{continue}} = -\infty \qquad \text{once } B \text{ steps are written},

and accuracy on competition mathematics rose with the budget.

*Implementation:* :func:`generativeaikit.reasoning.systems.prompting.budget_processor` is a
logits processor for :func:`~generativeaikit.reasoning.systems.lm.complete`, and
:func:`~generativeaikit.reasoning.systems.prompting.budget_curve` caps the scratchpad model on
a mix of two- and three-digit sums. Accuracy climbs in two steps, as the budget
passes each problem size; no fine-tuning on curated traces is involved.

*References:* N. Muennighoff, Z. Yang, W. Shi, X. L. Li, L. Fei-Fei, H. Hajishirzi,
L. Zettlemoyer, P. Liang, E. Candès and T. Hashimoto, "s1: simple test-time
scaling", arXiv preprint (2025),
`arXiv:2501.19393 <https://arxiv.org/abs/2501.19393>`__.

.. minigallery:: ../../examples/reasoning/prompting/plot_16_budget_forcing.py

2025 -- Monitoring the chain of thought
---------------------------------------

Bowen Baker et al. watched a reasoning model learn to cheat on coding tasks, for example by
making the tests pass without solving the problem. Its chain of thought often announced the
plan, and GPT-4o, a weaker model, caught more cheating by reading the chain than by
reading the actions alone. Putting this monitor into the reward worked at first. With more
optimization the model kept cheating and stopped saying so. If a thought :math:`z` comes before
an action :math:`a`, a penalty on the thought gives

.. math::

   J(\theta) = \mathbb E_{z \sim \pi_\theta,\; a \sim \pi_\theta(\cdot \mid z)}
   \big[ r(a) - \lambda\, \mathbf 1[z = \text{hack}] \big],

whose optimum for any :math:`\lambda > 0` is an innocent thought followed by the hack. The
authors advise leaving the chain out of the reward, even at some cost in capability: a
"monitorability tax".

*Implementation:* :func:`generativeaikit.reasoning.systems.monitoring.train_monitored_policy`
follows the exact policy gradient of a policy with one binary thought and one binary action,
where the hack earns 1 and honest work 0.5. Without a penalty it ends up hacking 99.6% of the
time and every hack is announced. With a penalty of 1 on the thought the hack rate first dips
from 0.155 to 0.124, then climbs to 99.8%, and 0.1% of the hacks are announced.
The monitor is a perfect reader of one bit; a real one has to interpret text.

*References:* B. Baker, J. Huizinga, L. Gao, Z. Dou, M. Y. Guan, A. Madry, W. Zaremba,
J. Pachocki and D. Farhi, "Monitoring reasoning models for misbehavior and the risks of
promoting obfuscation" (2025),
`arXiv:2503.11926 <https://arxiv.org/abs/2503.11926>`__.

.. minigallery:: ../../examples/reasoning/verification/plot_26_cot_monitoring.py
