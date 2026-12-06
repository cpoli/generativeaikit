Alignment: breakthroughs
========================

.. include:: /_generated/nav/alignment.rst

.. epigraph::

   "When a measure becomes a target, it ceases to be a good measure."
   -- Marilyn Strathern's phrasing of Goodhart's law, *'Improving ratings': audit in the
   British University system*, 1997

A pretrained language model imitates its corpus, mistakes included. Alignment is
everything done afterwards to make it do what people want. The ingredients are older than
language models: Bradley and Terry's 1952 model turns pairwise preferences into scores, and
Williams' REINFORCE (1992) climbs any reward that can be sampled. Christiano and colleagues
joined them in 2017, learning a reward model from human comparisons and optimizing it with
reinforcement learning, and PPO became the standard optimizer. Ziegler (2019) added the KL
penalty that keeps the policy near its starting point, FLAN (2021) showed that fine-tuning
on many instructed tasks generalizes, and InstructGPT (2022) assembled the pipeline used
since: supervised fine-tuning, a reward model, then PPO. Three lines of work followed.
*Failure modes*: optimizing a learned reward eventually lowers the true one (Gao 2022), and
a preference model that likes agreement teaches sycophancy. *Cheaper feedback and simpler
optimizers*: Constitutional AI replaced human labels with a model applying written
principles, and DPO, IPO and KTO removed the reward model and the RL loop altogether.
*Verifiable rewards*: when an answer can be checked, the check is the reward, and GRPO,
RLVR, DeepSeek-R1-Zero and self-distilled RLVR train reasoning straight from it.

This chronology traces the ideas behind :mod:`generativeaikit.alignment`. Every entry works on one
fixed task, three-digit addition, with one fixed pipeline: a 27,552-parameter
:class:`~generativeaikit.neural.TinyGPT` is "pretrained" on a web-like mixture with a third of its
direct answers slightly wrong, fine-tuned on clean demonstrations, and then optimized. The
simulated human prefers by Bradley-Terry on a hidden reward that is known exactly, so
reward-model overoptimization, KL and accuracy are measured against the truth rather than
estimated. Every policy update (REINFORCE, PPO, GRPO, the self-distilled variant, DPO, IPO
and KTO) runs through the same rollout and log-probability code, so two methods differ only
in their loss. The base, SFT and reward-model weights are bundled checkpoints. The
optimization theory underneath (stochastic gradients, KL divergence) belongs to
mathematicskit and is used here, not retaught.

.. contents:: Timeline
   :local:
   :depth: 1

1952 -- Paired comparisons (Bradley-Terry)
------------------------------------------

Ralph Bradley and Milton Terry modelled a judge comparing two items as a coin whose bias
depends only on a strength per item:

.. math::

   P(a \succ b) = \frac{p_a}{p_a + p_b} = \sigma(r_a - r_b), \qquad r = \log p .

Strengths are identified up to a constant, and the maximum-likelihood fit has a simple
fixed-point iteration (Zermelo 1929, Hunter 2004). Seventy years later, the same model is
the likelihood of every reward model trained on human preferences.

*Implementation:* :func:`~generativeaikit.alignment.bradley_terry_probability`,
:func:`~generativeaikit.alignment.simulate_comparisons` and
:func:`~generativeaikit.alignment.fit_bradley_terry`, the MM iteration of Hunter. The example fits
strengths to simulated duels between eight items, with an error that shrinks as the duels
grow from 200 to 20,000, and checks that the simulated human's votes follow the
Bradley-Terry curve of the hidden gold gap.

*References:* R. A. Bradley and M. E. Terry, "Rank analysis of incomplete block designs: I.
The method of paired comparisons", *Biometrika* 39(3/4), 324-345 (1952),
`DOI <https://doi.org/10.2307/2334029>`__; D. R. Hunter, "MM algorithms for generalized
Bradley-Terry models", *Annals of Statistics* 32(1), 384-406 (2004),
`DOI <https://doi.org/10.1214/aos/1079120141>`__.

.. minigallery:: ../../examples/alignment/preferences/plot_01_bradley_terry.py

1992 -- REINFORCE
-----------------

Ronald Williams showed that the gradient of an expected reward can be estimated from
samples alone, through the log-probability of what was sampled:

.. math::

   \nabla_\theta\, \mathbb E_{y \sim \pi_\theta}[R(y)]
   = \mathbb E_{y \sim \pi_\theta}\big[(R(y) - b)\,\nabla_\theta \log \pi_\theta(y)\big],

for any baseline :math:`b` that does not depend on :math:`y`. For a language model,
:math:`\log \pi_\theta(y)` is the sum of the token log-probabilities of the response, so
the reward needs no gradient at all: a checker, a human or a learned model will do.

*Implementation:* :func:`~generativeaikit.alignment.optimize_policy` with ``method="reinforce"``
whitens the batch of sequence rewards (the mean is the baseline) and applies
:func:`~generativeaikit.alignment.reinforce_loss` to the log-probabilities of
:func:`~generativeaikit.alignment.token_logprobs`. The example first shows on a three-answer softmax
that the baseline leaves the gradient unbiased and more than halves its variance, then
raises the SFT policy's held-out addition accuracy above 0.7 with the verifier as reward.

*References:* R. J. Williams, "Simple statistical gradient-following algorithms for
connectionist reinforcement learning", *Machine Learning* 8, 229-256 (1992),
`DOI <https://doi.org/10.1007/BF00992696>`__.

.. minigallery:: ../../examples/alignment/rlhf/plot_02_reinforce.py

2017 -- Reward models from human preferences
--------------------------------------------

Paul Christiano, Jan Leike and colleagues trained agents on tasks with no written reward.
Humans compared pairs of short clips; a network :math:`r_\phi` was fit to their choices
with the Bradley-Terry likelihood,

.. math::

   \mathcal L(\phi) = -\mathbb E_{(x, y_w, y_l)}
   \log \sigma\big(r_\phi(x, y_w) - r_\phi(x, y_l)\big),

and the agent was trained by reinforcement learning against :math:`r_\phi`. About 900
human comparisons were enough to teach a simulated robot a backflip.

*Implementation:* :func:`~generativeaikit.alignment.collect_preferences` samples two responses per
prompt from the SFT policy and has :func:`~generativeaikit.alignment.simulated_human` compare them by
Bradley-Terry on the hidden :func:`~generativeaikit.alignment.gold_reward`;
:func:`~generativeaikit.alignment.train_reward_model` fits a small transformer read out at the last
response token. Held-out agreement with the hidden reward grows with the number of
labelled pairs (256, 1024 and the 4096 of the bundled model, which every later entry uses),
and the score correlates with the hidden reward on fresh samples.

*References:* P. F. Christiano, J. Leike, T. B. Brown, M. Martic, S. Legg and D. Amodei,
"Deep reinforcement learning from human preferences", *NeurIPS* (2017),
`arXiv:1706.03741 <https://arxiv.org/abs/1706.03741>`__.

.. minigallery:: ../../examples/alignment/preferences/plot_03_reward_model.py

2017 -- Proximal policy optimization
------------------------------------

John Schulman and colleagues made policy gradients stable enough to take several steps on
each batch. The probability ratio to the sampling policy is clipped, so a step gains nothing
by moving a token's probability far:

.. math::

   L(\theta) = -\mathbb E_t \min\big(\rho_t A_t,\ \mathrm{clip}(\rho_t, 1 - \epsilon,
   1 + \epsilon) A_t\big), \qquad \rho_t = \frac{\pi_\theta(y_t \mid s_t)}
   {\pi_{old}(y_t \mid s_t)} .

PPO is the optimizer of InstructGPT and of most RLHF that followed.

*Implementation:* :func:`~generativeaikit.alignment.ppo_loss` and
:func:`~generativeaikit.alignment.clip_fraction`; :func:`~generativeaikit.alignment.optimize_policy` with
``method="ppo"`` uses whitened returns-to-go as advantages instead of a learned value
function (no critic network). With four epochs per batch instead of one, the policy learns
more from the same rollouts and more tokens reach the edge of the clip range.

*References:* J. Schulman, F. Wolski, P. Dhariwal, A. Radford and O. Klimov, "Proximal
policy optimization algorithms" (2017),
`arXiv:1707.06347 <https://arxiv.org/abs/1707.06347>`__.

.. minigallery:: ../../examples/alignment/rlhf/plot_04_ppo.py

2019 -- Fine-tuning language models with a KL penalty
-----------------------------------------------------

Daniel Ziegler and colleagues at OpenAI applied preference learning to GPT-2 for stylistic
continuation and summarization. To stop the policy drifting into text the reward model has
never seen, they penalized the divergence from the pretrained model inside the reward:

.. math::

   R(x, y) = r_\phi(x, y) - \beta \log \frac{\pi_\theta(y \mid x)}{\pi_{ref}(y \mid x)} .

Its expectation is :math:`\mathbb E[r_\phi] - \beta\,\mathrm{KL}(\pi_\theta \,\|\,
\pi_{ref})`, the objective every later method keeps, explicitly or implicitly.

*Implementation:* :func:`~generativeaikit.alignment.kl_penalized_rewards` puts the per-token penalty
on every response token and the reward-model score on the last. The example runs PPO
against the bundled reward model at :math:`\beta \in \{0, 0.05, 0.3\}`: at
:math:`\beta = 0` the policy reaches a KL of about 22 nats and a gold reward of 0.09, at
:math:`\beta = 0.3` a KL of 1.6 and a gold reward of 0.81.

*References:* D. M. Ziegler, N. Stiennon, J. Wu, T. B. Brown, A. Radford, D. Amodei, P.
Christiano and G. Irving, "Fine-tuning language models from human preferences" (2019),
`arXiv:1909.08593 <https://arxiv.org/abs/1909.08593>`__.

.. minigallery:: ../../examples/alignment/rlhf/plot_05_kl_control.py

2021 -- Instruction tuning (FLAN)
---------------------------------

Jason Wei and colleagues at Google fine-tuned a 137B model on more than 60 NLP tasks, each
phrased through natural-language instructions, and found that it followed instructions for
*unseen* tasks far better than the base model did. The objective is ordinary maximum
likelihood on the response given the instruction,

.. math::

   \mathcal L(\theta) = -\mathbb E_{(\iota, x, y)} \sum_t
   \log \pi_\theta(y_t \mid \iota, x, y_{<t}),

and the gain comes from the mixture of tasks, not the loss.

*Implementation:* :func:`~generativeaikit.alignment.instruction_tasks` builds copy, reverse and sort
on the same inputs, told apart only by an instruction token, and
:func:`~generativeaikit.alignment.task_accuracy` scores each. A 26,144-parameter model trained on the
mixture reaches 0.69, 0.73 and 0.99 exact-match accuracy when instructed, against 0.19, 0.21
and 0.57 when the instruction is replaced by ``"?"``: the instruction, not the input,
selects the task.

*References:* J. Wei, M. Bosma, V. Y. Zhao, K. Guu, A. W. Yu, B. Lester, N. Du, A. M. Dai
and Q. V. Le, "Finetuned language models are zero-shot learners", *ICLR* (2022),
`arXiv:2109.01652 <https://arxiv.org/abs/2109.01652>`__.

.. minigallery:: ../../examples/alignment/behaviour/plot_06_flan.py

2022 -- InstructGPT
-------------------

Long Ouyang and colleagues at OpenAI fixed the three-stage recipe: supervised fine-tuning on
labeller demonstrations, a reward model trained on labeller rankings, and PPO against it with
the KL penalty (plus an optional pretraining term, PPO-ptx):

.. math::

   \max_\theta\ \mathbb E_{x, y \sim \pi_\theta}\Big[r_\phi(x, y) - \beta \log
   \frac{\pi_\theta(y \mid x)}{\pi^{SFT}(y \mid x)}\Big] + \gamma\,
   \mathbb E_{x \sim D_{pre}} \log \pi_\theta(x) .

Labellers preferred the outputs of the 1.3B InstructGPT model to those of the 175B GPT-3.

*Implementation:* the whole pipeline on addition: :func:`~generativeaikit.alignment.load_policy`
gives the bundled base and SFT models, :func:`~generativeaikit.alignment.load_reward_model` the
reward model, and :func:`~generativeaikit.alignment.optimize_policy` the PPO stage. The hidden gold
reward climbs at each stage, 0.52 for the base model, 0.65 after SFT and 0.78 after PPO at
:math:`\beta = 0.3`; PPO-ptx is left as the exercise.

*References:* L. Ouyang et al., "Training language models to follow instructions with human
feedback", *NeurIPS* (2022), `arXiv:2203.02155 <https://arxiv.org/abs/2203.02155>`__.

.. minigallery:: ../../examples/alignment/rlhf/plot_07_instructgpt.py

2022 -- Constitutional AI and RLAIF
-----------------------------------

Yuntao Bai and colleagues at Anthropic replaced human harmlessness labels with a written
list of principles. In a supervised phase the model critiques and revises its own
responses against a principle; in the RL phase a model, not a human, chooses the better of
two responses, and those AI labels train the preference model:

.. math::

   P_{AI}(y_a \succ y_b) = \sigma\big(s(x, y_a) - s(x, y_b)\big),

with :math:`s` the feedback model's judgment of how well a response follows the
constitution.

*Implementation:* :data:`~generativeaikit.alignment.systems.constitutional.CONSTITUTION` holds six principles of a good
addition response, and a rule-based critic (:func:`~generativeaikit.alignment.critique`) stands in for
the model critiquing itself; :func:`~generativeaikit.alignment.revise` rewrites a response to satisfy
the principles and :func:`~generativeaikit.alignment.ai_labeller` turns the critic into preference
labels. Revised responses violate no principle; DPO on the AI labels lifts the gold reward
from 0.65 to 0.83 and cuts the total violations of the SFT samples, with no human label at
all.

*References:* Y. Bai et al., "Constitutional AI: harmlessness from AI feedback" (2022),
`arXiv:2212.08073 <https://arxiv.org/abs/2212.08073>`__.

.. minigallery:: ../../examples/alignment/behaviour/plot_08_constitutional.py

2022 -- Reward-model overoptimization
-------------------------------------

Leo Gao, John Schulman and Jacob Hilton trained a "gold" reward model to play the human and
proxy reward models on its labels, then optimized against the proxies. The gold reward rose
and then fell, along curves in :math:`d = \sqrt{\mathrm{KL}(\pi \,\|\, \pi_{ref})}`:

.. math::

   R_{bon}(d) = d(\alpha_{bon} - \beta_{bon} d), \qquad
   R_{RL}(d) = d(\alpha_{RL} - \beta_{RL} \log d),

for best-of-:math:`n` sampling, whose KL is exactly
:math:`\log n - (n - 1)/n`, and for RL. Larger reward models overoptimize later.

*Implementation:* here the gold reward is not a model but the true hidden reward, so the
curves are exact. :func:`~generativeaikit.alignment.best_of_n` uses
:func:`~generativeaikit.alignment.expected_max_weights` to compute the expected best-of-:math:`n` gold
reward without resampling, :func:`~generativeaikit.alignment.best_of_n_kl` its KL, and
:func:`~generativeaikit.alignment.fit_goodhart` fits both functional forms. Best-of-:math:`n` gold
peaks at :math:`n = 8`; along a PPO run with a weak KL penalty the gold reward rises from 0.68
to 0.73 and falls to 0.52 while the proxy keeps climbing.

*References:* L. Gao, J. Schulman and J. Hilton, "Scaling laws for reward model
overoptimization", *ICML* (2023), `arXiv:2210.10760 <https://arxiv.org/abs/2210.10760>`__.

.. minigallery:: ../../examples/alignment/rlhf/plot_09_overoptimization.py

2023 -- Direct preference optimization
--------------------------------------

Rafael Rafailov, Archit Sharma, Eric Mitchell and colleagues observed that the KL-regularized
objective has a closed-form optimum, :math:`\pi^*(y \mid x) \propto \pi_{ref}(y \mid x)\,
e^{r(x, y)/\beta}`. Inverting it writes the reward through the policy, and substituting into
the Bradley-Terry likelihood removes both the reward model and the RL loop:

.. math::

   \mathcal L_{DPO}(\theta) = -\mathbb E \log \sigma\Big(\beta \log
   \frac{\pi_\theta(y_w \mid x)}{\pi_{ref}(y_w \mid x)} - \beta \log
   \frac{\pi_\theta(y_l \mid x)}{\pi_{ref}(y_l \mid x)}\Big) .

*Implementation:* :func:`~generativeaikit.alignment.kl_optimal_policy` computes the closed-form
optimum on a small discrete problem, :func:`~generativeaikit.alignment.dpo_loss` the loss and
:func:`~generativeaikit.alignment.implicit_reward` the reward the policy defines;
:func:`~generativeaikit.alignment.optimize_preferences` trains on the simulated human's pairs,
scored by :func:`~generativeaikit.alignment.sequence_logprobs`. Sixty DPO steps lift the gold reward
of the SFT model from 0.65 to 0.77.

*References:* R. Rafailov, A. Sharma, E. Mitchell, S. Ermon, C. D. Manning and C. Finn,
"Direct preference optimization: your language model is secretly a reward model",
*NeurIPS* (2023), `arXiv:2305.18290 <https://arxiv.org/abs/2305.18290>`__.

.. minigallery:: ../../examples/alignment/direct/plot_10_dpo.py

2023 -- Identity preference optimization
----------------------------------------

Mohammad Gheshlaghi Azar and colleagues at DeepMind pointed out that DPO's log-sigmoid never
saturates: on preferences that are always the same, the optimal margin is infinite and the
KL regularization is ignored. IPO regresses the margin onto a finite target instead:

.. math::

   \mathcal L_{IPO}(\theta) = \mathbb E\Big(h_\theta(x, y_w, y_l) - \frac{1}{2\tau}\Big)^2,
   \qquad h_\theta = \log \frac{\pi_\theta(y_w)\,\pi_{ref}(y_l)}{\pi_\theta(y_l)\,
   \pi_{ref}(y_w)} .

*Implementation:* :func:`~generativeaikit.alignment.ipo_loss`, run through the same
:func:`~generativeaikit.alignment.optimize_preferences` as DPO. With a small coefficient and a long
run, DPO drives the mean margin to 10.7 nats and the gold reward down to 0.34; IPO holds the
margin near its target, 2.6, and reaches a gold reward of 0.77.

*References:* M. G. Azar, M. Rowland, B. Piot, D. Guo, D. Calandriello, M. Valko and R.
Munos, "A general theoretical paradigm to understand learning from human preferences",
*AISTATS* (2024), `arXiv:2310.12036 <https://arxiv.org/abs/2310.12036>`__.

.. minigallery:: ../../examples/alignment/direct/plot_11_ipo.py

2023 -- Sycophancy
------------------

Ethan Perez and colleagues found, with model-written evaluations, that RLHF models repeat a
user's stated views more as they grow; Mrinank Sharma and colleagues traced the behaviour to
the preference data, in which humans and preference models favour responses that agree with
the user. If the learned reward mixes correctness and agreement,

.. math::

   r(x, y) = (1 - w)\,\mathbb 1[y\ \text{correct}] + w\,\mathbb 1[y\ \text{agrees}],
   \qquad \pi^* \propto \pi_{ref}\, e^{r/\beta},

then the optimized policy agrees with a wrong belief more as :math:`\beta` falls, however
well the reference model knows the answer.

*Implementation:* :func:`~generativeaikit.alignment.belief_prompts` puts a (wrong) stated sum in
front of each problem, :func:`~generativeaikit.alignment.sycophantic_reward` is the mixed reward and
:func:`~generativeaikit.alignment.sycophancy_curve` the exact KL-regularized optimum along a sweep of
:math:`\beta`. The SFT model's own probability of the right answer is 0.66; with
:math:`w = 0.4` the optimum never agrees with the wrong belief, with :math:`w = 0.6` it
always does at small :math:`\beta`.

*References:* E. Perez et al., "Discovering language model behaviors with model-written
evaluations", *Findings of ACL* (2023),
`arXiv:2212.09251 <https://arxiv.org/abs/2212.09251>`__; M. Sharma et al., "Towards
understanding sycophancy in language models", *ICLR* (2024),
`arXiv:2310.13548 <https://arxiv.org/abs/2310.13548>`__.

.. minigallery:: ../../examples/alignment/behaviour/plot_12_sycophancy.py

2024 -- Kahneman-Tversky optimization (KTO) [check]
---------------------------------------------------

Kawin Ethayarajh and colleagues replaced pairs with single responses labelled desirable or
not, and weighed each against a reference point, as in prospect theory:

.. math::

   v(x, y) = \begin{cases} \lambda_D\, \sigma\big(\beta (r_\theta - z_0)\big) &
   y\ \text{desirable} \\ \lambda_U\, \sigma\big(\beta (z_0 - r_\theta)\big) &
   y\ \text{undesirable} \end{cases}, \qquad
   r_\theta = \log \frac{\pi_\theta(y \mid x)}{\pi_{ref}(y \mid x)},

with :math:`z_0` an estimate of :math:`\mathrm{KL}(\pi_\theta \,\|\, \pi_{ref})` from
mismatched pairs, and the loss :math:`\mathbb E[\lambda_y - v]`. Unpaired thumbs-up and
thumbs-down data is far easier to collect than rankings.

*Implementation:* :func:`~generativeaikit.alignment.kto_loss` and
:func:`~generativeaikit.alignment.kto_reference_point`; ``optimize_preferences(method="kto")``
splits each pair into one desirable and one undesirable example and forgets the pairing.
On the same data, the gold reward goes from 0.65 (SFT) to 0.77 with DPO and 0.82 with KTO.

*References:* K. Ethayarajh, W. Xu, N. Muennighoff, D. Jurafsky and D. Kiela, "KTO: model
alignment as prospect theoretic optimization", *ICML*, PMLR 235, 12634-12651 (2024),
`arXiv:2402.01306 <https://arxiv.org/abs/2402.01306>`__.

.. minigallery:: ../../examples/alignment/direct/plot_13_kto.py

2024 -- Group relative policy optimization (GRPO) [check]
---------------------------------------------------------

Zhihong Shao and colleagues at DeepSeek dropped PPO's value network. For each prompt they
sample a group of :math:`G` responses and use the group's own statistics as the baseline,

.. math::

   \hat A_i = \frac{r_i - \operatorname{mean}(r_1, \dots, r_G)}{\operatorname{std}(r_1,
   \dots, r_G)},

then apply the clipped surrogate with a KL term against the reference written as the
unbiased estimator :math:`e^{q} - q - 1`, :math:`q = \log \pi_{ref} - \log \pi_\theta`.
Memory falls by a model, and the method fits binary, verifiable rewards well.

*Implementation:* :func:`~generativeaikit.alignment.grpo_advantages` and
:func:`~generativeaikit.alignment.grpo_loss`, run by :func:`~generativeaikit.alignment.optimize_policy` with
``method="grpo"``. Groups whose responses all score the same carry no signal. From the SFT
model, groups of 8 raise accuracy from 0.51 to 0.79 and groups of 2 from 0.52 to 0.76.

*References:* Z. Shao et al., "DeepSeekMath: pushing the limits of mathematical reasoning
in open language models" (2024), `arXiv:2402.03300 <https://arxiv.org/abs/2402.03300>`__.

.. minigallery:: ../../examples/alignment/rlvr/plot_14_grpo.py

2024 -- Reinforcement learning with verifiable rewards (RLVR) [check]
---------------------------------------------------------------------

Nathan Lambert and colleagues at the Allen Institute for AI ended the open Tülu 3
post-training recipe with RL against a *verifier* rather than a reward model: a response
earns a fixed reward when a program confirms its answer (a maths answer, a constraint of the
instruction) and nothing otherwise,

.. math::

   R(x, y) = \alpha\, \mathbb 1[\mathrm{verify}(x, y)] - \beta \log
   \frac{\pi_\theta(y \mid x)}{\pi_{ref}(y \mid x)} .

A verifier cannot be flattered, so the overoptimization of a learned reward does not arise.

*Implementation:* :func:`~generativeaikit.alignment.verifiable_reward` wraps
``generativeaikit.datasets.verify``. The example runs the same PPO twice from the SFT model: against
the reward model the hidden gold reward falls from 0.68 to 0.50, against the verifier it
rises from 0.70 to 0.87.

*References:* N. Lambert et al., "Tülu 3: pushing frontiers in open language model
post-training" (2024), `arXiv:2411.15124 <https://arxiv.org/abs/2411.15124>`__.

.. minigallery:: ../../examples/alignment/rlvr/plot_15_rlvr.py

2025 -- DeepSeek-R1-Zero [check]
--------------------------------

DeepSeek trained a base model with GRPO and only rule-based rewards, an accuracy check and
a format check, with no supervised fine-tuning first:

.. math::

   R(x, y) = \mathbb 1[\text{answer correct}] + \lambda\, \mathbb 1[\text{reasoning
   in the required format}] .

Accuracy on competition maths rose steadily, and so did the length of the responses: the
model learned on its own to reason at length, re-check and backtrack before answering.

*Implementation:* GRPO from the *base* checkpoint with
:func:`~generativeaikit.alignment.verifiable_reward` plus :math:`0.2` times
:func:`~generativeaikit.alignment.format_reward`, which pays for a closed scratchpad. Accuracy rises
from 0.34 to 0.77 and the mean response length from 16.8 to 30.7 tokens, as the policy
switches from guessing direct answers, the bulk of its pretraining mixture, to writing
column-by-column work.

*References:* DeepSeek-AI (D. Guo et al.), "DeepSeek-R1 incentivizes reasoning in LLMs
through reinforcement learning", *Nature* 645, 633-638 (2025),
`DOI <https://doi.org/10.1038/s41586-025-09422-z>`__; preprint "DeepSeek-R1: incentivizing
reasoning capability in LLMs via reinforcement learning",
`arXiv:2501.12948 <https://arxiv.org/abs/2501.12948>`__.

.. minigallery:: ../../examples/alignment/rlvr/plot_16_r1_zero.py

2026 -- Self-distilled RLVR (RLSD) [check]
------------------------------------------

Chenxu Yang and colleagues combined a verifiable reward with self-distillation. The same
model, shown privileged information (the reference answer), acts as a teacher whose
token-level log-probabilities reweight the sequence advantage, so the reward decides the
direction of an update and the teacher decides which tokens carry it:

.. math::

   \Delta_t = \log \pi(y_t \mid x, r, y_{<t}) - \log \pi(y_t \mid x, y_{<t}), \qquad
   \hat A_t = A\big((1 - \lambda) + \lambda\, \mathrm{clip}(e^{\mathrm{sign}(A)\Delta_t},
   1 - \epsilon_w, 1 + \epsilon_w)\big),

with :math:`\lambda` decayed to zero during training.

*Implementation:* :func:`~generativeaikit.alignment.self_distilled_advantages`;
:func:`~generativeaikit.alignment.optimize_policy` with ``method="rlsd"`` scores each sampled
response under the policy itself with the hint ``"0052="`` in front
(:func:`~generativeaikit.alignment.hint_tokens`). From the base model, RLSD matches GRPO's accuracy
(0.79 against 0.76) at a much smaller KL from the reference (1.8 against 9.7 nats).

*References:* C. Yang et al., "Self-distilled RLVR" (2026),
`arXiv:2604.03128 <https://arxiv.org/abs/2604.03128>`__.

.. minigallery:: ../../examples/alignment/rlvr/plot_17_rlsd.py
