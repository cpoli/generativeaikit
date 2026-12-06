Neural networks: breakthroughs
==============================

.. include:: /_generated/nav/neural.rst

.. epigraph::

   "We describe a new learning procedure, back-propagation, for networks of
   neurone-like units."
   -- Rumelhart, Hinton and Williams, 1986

   "The ability to create useful new features distinguishes back-propagation
   from earlier, simpler methods such as the perceptron-convergence procedure."
   -- the same abstract

Every model in generativeaikit is a neural network trained by gradient descent on
:mod:`generativeaikit.neural`, a few thousand lines of NumPy. This page follows the ideas that
engine is made of. It starts with the logical neuron of 1943 and the learning rules of
the perceptron era. Next come the limits Minsky and Papert proved for one layer, and
the two halves of automatic differentiation, forward and reverse mode. Backpropagation
then made hidden layers trainable, and universal approximation and convolution showed
what those layers could represent.

The second half is about depth. Hochreiter showed in 1991 why gradients vanish through
many layers. The fixes arrived two decades later, and each is now a line in a modern
training script: variance-preserving initialization, rectifiers, dropout, Adam, batch
and layer normalization, residual connections, gradient checkpointing and decoupled
weight decay.

Each entry gives the problem, the method and its key equation, and links the code and
a gallery example that reproduce it on a toy problem. The examples run in seconds:
networks of at most a few tens of thousands of parameters trained on 2D points, 8x8
digits or random inputs, never the original benchmarks. Mechanisms the engine does not
ship (the perceptron rule, dual numbers, batch norm, checkpointing) live in
:mod:`generativeaikit.neural.systems.history`.

.. contents:: Timeline
   :local:
   :depth: 1

1943 -- McCulloch and Pitts's threshold neuron
----------------------------------------------

Warren McCulloch and Walter Pitts modelled a neuron as an all-or-none device. It fires
when the weighted sum of its binary inputs reaches a threshold:

.. math::

    y = \mathbf{1}\Big[\sum_i w_i x_i \ge \theta\Big].

With suitable weights and thresholds, single units compute AND, OR and NOT, so networks
of them compute any Boolean function, and with loops they can hold state. The weights
were set by hand; nothing was learned yet. XOR needs two layers, because no single
threshold separates :math:`\{01, 10\}` from :math:`\{00, 11\}`.

*Implementation:* :func:`~generativeaikit.neural.systems.history.threshold_unit`,
:func:`~generativeaikit.neural.systems.history.gate` and
:func:`~generativeaikit.neural.systems.history.xor_network`, with hand-set weights in
:data:`~generativeaikit.neural.systems.history.threshold.GATES`. The original also had absolute inhibitory
inputs, which a negative weight replaces here.

*References:* W. S. McCulloch and W. Pitts, "A logical calculus of the ideas immanent in
nervous activity", *Bulletin of Mathematical Biophysics* 5, 115--133, 1943.

.. minigallery:: ../../examples/neural/foundations/plot_01_threshold_logic.py

1958 -- Rosenblatt's perceptron and its convergence theorem
-----------------------------------------------------------

Frank Rosenblatt made the threshold unit learn. After each mistake on an example
:math:`(x, y)` with :math:`y \in \{-1, +1\}`, the perceptron adds the example to its
weights:

.. math::

    w \leftarrow w + y\,x \quad \text{if } y\, w^\top x \le 0,
    \qquad \text{mistakes} \le \Big(\frac{R}{\gamma}\Big)^2.

Novikoff proved the bound in 1962. If some unit vector separates the data with margin
:math:`\gamma` and every input has norm at most :math:`R`, the rule makes at most
:math:`(R/\gamma)^2` mistakes, in any order of presentation.

*Implementation:* :func:`~generativeaikit.neural.systems.history.perceptron` and
:func:`~generativeaikit.neural.systems.history.novikoff_bound` on 2D points. The Mark I
perceptron was a machine with random wiring from a 20x20 photocell retina; here it is
one weight vector.

*References:* F. Rosenblatt, "The perceptron: a probabilistic model for information
storage and organization in the brain", *Psychological Review* 65 (6), 386--408, 1958;
A. B. J. Novikoff, "On convergence proofs on perceptrons", *Symposium on the
Mathematical Theory of Automata*, 1962.

.. minigallery:: ../../examples/neural/foundations/plot_02_perceptron.py

1960 -- Widrow and Hoff's LMS rule (ADALINE)
--------------------------------------------

Bernard Widrow and Ted Hoff's ADALINE learned from the linear output before the
threshold, not from the thresholded decision. Their rule is stochastic gradient descent
on the squared error:

.. math::

    w \leftarrow w + \eta\,(d - w^\top x)\,x.

It is the first learning rule derived as a gradient. For a small enough step size it
converges to the least-squares solution, and above a critical step size it diverges.

*Implementation:* :func:`~generativeaikit.neural.systems.history.lms` against the closed form
:func:`~generativeaikit.neural.systems.history.least_squares`. ADALINE was built from
electrochemical memistors; here it is a NumPy loop.

*References:* B. Widrow and M. E. Hoff, "Adaptive switching circuits", *IRE WESCON
Convention Record*, part 4, 96--104, 1960.

.. minigallery:: ../../examples/neural/foundations/plot_03_adaline_lms.py

1964 -- Wengert's forward-mode automatic differentiation
--------------------------------------------------------

R. E. Wengert wrote a program as a list of elementary assignments and carried each
derivative along with its value, applying the chain rule one line at a time. This
computes derivatives exactly, with neither symbolic algebra nor finite differences. In
the language of dual numbers :math:`a + b\varepsilon` with :math:`\varepsilon^2 = 0`:

.. math::

    f(a + b\varepsilon) = f(a) + f'(a)\, b\,\varepsilon.

One forward pass gives one directional derivative, so a gradient in :math:`n` inputs
costs :math:`n` passes.

*Implementation:* :class:`~generativeaikit.neural.systems.history.Dual`,
:func:`~generativeaikit.neural.systems.history.jvp` and
:func:`~generativeaikit.neural.systems.history.forward_gradient`. Wengert's program generated
the derivative code; here operator overloading propagates the duals.

*References:* R. E. Wengert, "A simple automatic derivative evaluation program",
*Communications of the ACM* 7 (8), 463--464, 1964.

.. minigallery:: ../../examples/neural/foundations/plot_04_forward_mode.py

1969 -- Minsky and Papert: a single-layer perceptron cannot learn XOR
---------------------------------------------------------------------

Marvin Minsky and Seymour Papert's *Perceptrons* proved what single-layer perceptrons
cannot compute. The simplest case is XOR. A single threshold unit would need

.. math::

    0 < \theta, \quad w_1 \ge \theta, \quad w_2 \ge \theta, \quad w_1 + w_2 < \theta,

and the last inequality contradicts the sum of the middle two. The book's harder
results were about predicates such as parity and connectedness, which need units that
see the whole retina. Hidden layers remove the limit, but nobody yet knew how to train
them.

*Implementation:* a grid search finds no single unit, the perceptron rule never
converges, and a 2-4-2 tanh network from :class:`~generativeaikit.neural.MLP`, trained by
backpropagation, solves XOR. The book's order-:math:`k` predicates are not reproduced.

*References:* M. Minsky and S. Papert, *Perceptrons: An Introduction to Computational
Geometry*, MIT Press, 1969.

.. minigallery:: ../../examples/neural/foundations/plot_05_xor.py

1970 -- Linnainmaa's reverse-mode differentiation
-------------------------------------------------

Seppo Linnainmaa's master's thesis studied how rounding errors propagate through an
algorithm. Along the way it gave the reverse mode of automatic differentiation: record
the computation, then sweep it backwards and accumulate adjoints
:math:`\bar v = \partial L / \partial v`:

.. math::

    \bar v_i = \sum_{j:\, i \to j} \bar v_j \,\frac{\partial v_j}{\partial v_i}.

A single backward sweep gives the gradient with respect to every input at a few times
the cost of one evaluation, however many inputs there are. Backpropagation is this
algorithm applied to a network.

*Implementation:* the tape of :class:`~generativeaikit.neural.Tensor`, timed against
:func:`~generativeaikit.neural.systems.history.forward_gradient` as the number of inputs grows.
Linnainmaa's thesis had FORTRAN code for scalar operations; the engine works on arrays.

*References:* S. Linnainmaa, "Algoritmin kumulatiivinen pyöristysvirhe yksittäisten
pyöristysvirheiden Taylor-kehitelmänä" (The representation of the cumulative rounding
error of an algorithm as a Taylor expansion of the local rounding errors), master's
thesis, University of Helsinki, 1970.

.. minigallery:: ../../examples/neural/foundations/plot_06_reverse_mode.py

1986 -- Rumelhart, Hinton and Williams: backpropagation learns hidden representations
-------------------------------------------------------------------------------------

David Rumelhart, Geoffrey Hinton and Ronald Williams showed that reverse-mode gradients
train networks with hidden layers, and that the hidden units then discover useful
features of their own. The error signal moves backwards layer by layer:

.. math::

    \delta^{(l)} = \big(W^{(l+1)} \delta^{(l+1)}\big) \odot \sigma'\big(z^{(l)}\big),
    \qquad \frac{\partial L}{\partial W^{(l)}} = h^{(l-1)} \delta^{(l)\top}.

In their 8-3-8 encoder problem, eight one-hot patterns must pass through three hidden
units. The network learns a code close to binary to get them through.

*Implementation:* an 8-3-8 sigmoid :class:`~generativeaikit.neural.MLP` with a softmax output,
trained by :class:`~generativeaikit.neural.Adam`. The paper used a squared error and plain
gradient descent with momentum.

*References:* D. E. Rumelhart, G. E. Hinton and R. J. Williams, "Learning
representations by back-propagating errors", *Nature* 323, 533--536, 1986.

.. minigallery:: ../../examples/neural/foundations/plot_07_backprop_encoder.py

1989 -- Cybenko's universal approximation theorem
-------------------------------------------------

George Cybenko proved that one hidden layer is enough in principle. Finite sums

.. math::

    G(x) = \sum_{j=1}^{N} \alpha_j\, \sigma\big(w_j^\top x + b_j\big)

are dense in the continuous functions on the unit cube, for any continuous sigmoidal
:math:`\sigma`. Hornik, Stinchcombe and White proved a similar result in the same year.
The theorem says nothing about how large :math:`N` must be or how to find the weights.

*Implementation:* :func:`~generativeaikit.neural.systems.history.staircase` builds steep
sigmoids into a staircase whose sup error falls like :math:`1/N`, and trained 2-h-1
networks fit a 2D bump on a 21x21 grid. The theorem is existential; both
constructions are illustrations.

*References:* G. Cybenko, "Approximation by superpositions of a sigmoidal function",
*Mathematics of Control, Signals and Systems* 2, 303--314, 1989.

.. minigallery:: ../../examples/neural/foundations/plot_08_universal_approximation.py

1989 -- LeCun's convolutional network trained by backpropagation
----------------------------------------------------------------

Yann LeCun and colleagues at Bell Labs built the prior knowledge of images into the
architecture. Each hidden unit sees only a small patch, and all units of a feature map
share their weights, so the layer is a convolution:

.. math::

    h_{c}[i, j] = \sigma\Big(b_c + \sum_{c'} \sum_{u, v} K_{c c'}[u, v]\,
    x_{c'}[i + u, j + v]\Big).

Sharing cuts the number of free parameters and makes the features translation
equivariant. Trained end to end by backpropagation, the network read handwritten ZIP
codes from the US Postal Service.

*Implementation:* a small :class:`~generativeaikit.neural.Conv2d` network against a dense
network with the same parameter count, on 200 synthetic 8x8 seven-segment
``datasets.digits`` at random offsets. The original read 16x16 scans of
real ZIP codes.

*References:* Y. LeCun, B. Boser, J. S. Denker, D. Henderson, R. E. Howard, W. Hubbard
and L. D. Jackel, "Backpropagation applied to handwritten zip code recognition",
*Neural Computation* 1 (4), 541--551, 1989.

.. minigallery:: ../../examples/neural/foundations/plot_09_convolution.py

1991 -- Hochreiter's vanishing gradients (diploma thesis)
---------------------------------------------------------

Sepp Hochreiter's diploma thesis, supervised by Jürgen Schmidhuber in Wilfried Brauer's
group at TU München, analysed why backpropagation through time fails on long sequences.
The error signal reaching an early step or layer is a product of Jacobians,

.. math::

    \frac{\partial L}{\partial h_k}
    = \Big(\prod_{l=k+1}^{n} W_l^\top \operatorname{diag}\sigma'(z_l)\Big)
    \frac{\partial L}{\partial h_n},

so it shrinks or grows exponentially with the distance. The thesis was in German and
little read at first. Bengio, Simard and Frasconi published a similar analysis in 1994,
and the thesis led to the LSTM of 1997.

*Implementation:* :func:`~generativeaikit.neural.systems.history.layer_gradient_norms` measures
the gradient at every layer of fresh 2- to 20-layer feed-forward stacks with sigmoid,
tanh and ReLU units. The thesis analysed recurrent networks unrolled in time.

*References:* S. Hochreiter, "Untersuchungen zu dynamischen neuronalen Netzen", diploma
thesis, Institut für Informatik, Technische Universität München, 1991.

.. minigallery:: ../../examples/neural/deep/plot_10_vanishing_gradients.py

2010 -- Glorot and Bengio's initialization
------------------------------------------

Xavier Glorot and Yoshua Bengio tracked the variance of activations and gradients
through deep networks at initialization. Activations keep their scale going forward if
:math:`n_\text{in} \operatorname{Var}(W) = 1`, and gradients keep theirs going backward
if :math:`n_\text{out} \operatorname{Var}(W) = 1`. Their compromise was

.. math::

    \operatorname{Var}(W) = \frac{2}{n_\text{in} + n_\text{out}}.

Weights much smaller than this make the signal die out, and weights much larger make it
explode or saturate the units.

*Implementation:* :func:`~generativeaikit.neural.systems.history.activation_scales` on a 20-layer
tanh stack, followed by training an 8-layer tanh network on two moons with each
initialization. The engine's :func:`~generativeaikit.neural.xavier_normal` is the formula above.
The paper trained 5-layer networks on Shapeset and CIFAR-10.

*References:* X. Glorot and Y. Bengio, "Understanding the difficulty of training deep
feedforward neural networks", *AISTATS*, PMLR 9, 249--256, 2010.

.. minigallery:: ../../examples/neural/deep/plot_11_xavier_init.py

2010 -- Nair and Hinton's rectified linear units
------------------------------------------------

Vinod Nair and Geoffrey Hinton replaced the binary units of restricted Boltzmann
machines with rectified linear units. A year later Glorot, Bordes and Bengio showed that
deep supervised rectifier networks train without unsupervised pretraining. The
rectifier

.. math::

    \operatorname{relu}(z) = \max(0, z), \qquad \operatorname{relu}'(z) = \mathbf{1}[z > 0],

passes the gradient unchanged through every active unit, so it does not saturate. It is
exactly zero for about half of its inputs, which makes the representation sparse.

*Implementation:* the same 6-layer network on two spirals with sigmoid, tanh and ReLU
units, measuring the fraction of exactly-zero activations. The 2010 paper used noisy
rectified units in RBMs on NORB and faces.

*References:* V. Nair and G. E. Hinton, "Rectified linear units improve restricted
Boltzmann machines", *ICML*, 2010; X. Glorot, A. Bordes and Y. Bengio, "Deep sparse
rectifier neural networks", *AISTATS*, PMLR 15, 315--323, 2011.

.. minigallery:: ../../examples/neural/deep/plot_12_relu.py

2014 -- Dropout (Srivastava et al.)
-----------------------------------

Dropout, introduced by Hinton and colleagues in 2012 and analysed at length by
Srivastava et al., removes each hidden unit with probability :math:`p` at every
training step. The survivors are rescaled so the expected activation is unchanged:

.. math::

    \tilde h = \frac{m \odot h}{1 - p}, \qquad m_i \sim \operatorname{Bernoulli}(1 - p).

Each step trains a different thinned network, and all of them share weights. At test
time the full network approximates their geometric average, and units cannot rely on
particular partners, so a large network overfits a small dataset less.

*Implementation:* :class:`~generativeaikit.neural.Dropout` (inverted dropout, scaled at training
time) in a 2-128-128-2 ReLU network trained on 40 noisy two-moon points. The paper
scaled the weights at test time instead and used max-norm constraints.

*References:* N. Srivastava, G. Hinton, A. Krizhevsky, I. Sutskever and R.
Salakhutdinov, "Dropout: a simple way to prevent neural networks from overfitting",
*Journal of Machine Learning Research* 15, 1929--1958, 2014; G. E. Hinton et al.,
"Improving neural networks by preventing co-adaptation of feature detectors",
arXiv:1207.0580, 2012.

.. minigallery:: ../../examples/neural/deep/plot_13_dropout.py

2014 -- Adam (Kingma and Ba)
----------------------------

Diederik Kingma and Jimmy Ba combined momentum with a per-parameter step size taken from
a running average of squared gradients, as in RMSProp. Both averages are corrected for
their bias toward zero at the start:

.. math::

    m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t, \quad
    v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2, \quad
    \theta_t = \theta_{t-1} - \eta\,
    \frac{m_t / (1 - \beta_1^t)}{\sqrt{v_t / (1 - \beta_2^t)} + \epsilon}.

Each step is roughly :math:`\eta` in size whatever the scale of the gradient, so one
learning rate suits parameters whose gradients differ by orders of magnitude. With its
default hyperparameters, Adam became the default optimizer of deep learning.

*Implementation:* :class:`~generativeaikit.neural.Adam` against :class:`~generativeaikit.neural.SGD`, with
and without momentum, on an ill-conditioned quadratic and a 4-layer network on two
spirals. The paper's convergence proof was later found to be flawed (Reddi et al. 2018).
The optimizer is unchanged.

*References:* D. P. Kingma and J. Ba, "Adam: a method for stochastic optimization",
arXiv:1412.6980, 2014; *ICLR*, 2015.

.. minigallery:: ../../examples/neural/deep/plot_14_adam.py

2015 -- Batch normalization (Ioffe and Szegedy)
-----------------------------------------------

Sergey Ioffe and Christian Szegedy normalized every pre-activation over the mini-batch,
then let the network rescale it:

.. math::

    \hat z_i = \frac{z_i - \mu_B}{\sqrt{\sigma_B^2 + \epsilon}}, \qquad
    y_i = \gamma \hat z_i + \beta.

Gradients flow through :math:`\mu_B` and :math:`\sigma_B^2` too. Each layer then sees
inputs of a stable scale, which allows much higher learning rates and makes deep
sigmoid networks trainable. At test time, running averages replace the batch
statistics. The paper's explanation, reducing "internal covariate shift", has since been
disputed (Santurkar et al. 2018), but the method stayed.

*Implementation:* :class:`~generativeaikit.neural.systems.history.BatchNorm1d` and
:func:`~generativeaikit.neural.systems.history.batch_norm`, composed from engine operations,
in an 8-layer sigmoid network on two spirals. The paper normalized convolutional
Inception networks on ImageNet.

*References:* S. Ioffe and C. Szegedy, "Batch normalization: accelerating deep network
training by reducing internal covariate shift", *ICML*, PMLR 37, 448--456, 2015.

.. minigallery:: ../../examples/neural/deep/plot_15_batch_norm.py

2015 -- He initialization and residual networks
-----------------------------------------------

Kaiming He, Xiangyu Zhang, Shaoqing Ren and Jian Sun first corrected Glorot's variance
for rectifiers, which zero half their inputs: :math:`\operatorname{Var}(W) = 2 /
n_\text{in}`. Even so, plain networks with more layers trained worse. Their residual
networks then made each block learn a correction to the identity:

.. math::

    h_{l+1} = h_l + F(h_l), \qquad
    \frac{\partial h_{l+1}}{\partial h_l} = I + \frac{\partial F}{\partial h_l}.

The identity path carries the gradient through every block unchanged. A 152-layer
residual network won ImageNet 2015.

*Implementation:* :func:`~generativeaikit.neural.he_normal` in the ReLU stacks of the
vanishing-gradient example, and the same depth sweep of
:func:`~generativeaikit.neural.systems.history.layer_gradient_norms` with and without skip
connections, plus a 16-layer sigmoid network on two spirals that trains only with skips.
The paper's blocks were convolutional, with batch norm and projection shortcuts.

*References:* K. He, X. Zhang, S. Ren and J. Sun, "Delving deep into rectifiers:
surpassing human-level performance on ImageNet classification", *ICCV*, 2015; K. He, X.
Zhang, S. Ren and J. Sun, "Deep residual learning for image recognition",
arXiv:1512.03385, 2015; *CVPR*, 2016.

.. minigallery:: ../../examples/neural/deep/plot_16_resnet.py
   ../../examples/neural/deep/plot_10_vanishing_gradients.py

2016 -- Layer normalization (Ba, Kiros and Hinton)
--------------------------------------------------

Jimmy Ba, Jamie Kiros and Geoffrey Hinton moved the normalization statistics from the
batch to the features of one sample:

.. math::

    \mu = \frac{1}{d}\sum_{j} z_j, \qquad
    \sigma^2 = \frac{1}{d}\sum_{j} (z_j - \mu)^2, \qquad
    y_j = \gamma_j \frac{z_j - \mu}{\sqrt{\sigma^2 + \epsilon}} + \beta_j.

A sample's output no longer depends on its batch. Training and test compute the same
thing, a batch of one works, and recurrent networks can normalize at every time step.
It became the normalization of the Transformer.

*Implementation:* the engine's :class:`~generativeaikit.neural.LayerNorm` against
:class:`~generativeaikit.neural.systems.history.BatchNorm1d`: how one sample's output varies with
its batch, and 4-layer tanh networks trained with batches of 2, 8 and 64. The paper
normalized recurrent networks on language and image-caption tasks.

*References:* J. L. Ba, J. R. Kiros and G. E. Hinton, "Layer normalization",
arXiv:1607.06450, 2016.

.. minigallery:: ../../examples/neural/deep/plot_17_layer_norm.py

2016 -- Gradient checkpointing (Chen et al.)
--------------------------------------------

Tianqi Chen, Bing Xu, Chiyuan Zhang and Carlos Guestrin traded compute for memory. They
stored only the inputs of :math:`k` segments of an :math:`n`-layer network and
recomputed each segment during the backward pass:

.. math::

    \text{memory} \approx k + \frac{n}{k}, \qquad
    \min_k \Big(k + \frac{n}{k}\Big) = 2\sqrt{n} \ \text{at}\ k = \sqrt{n},

for one extra forward pass, and :math:`O(\log n)` memory if segments are checkpointed
recursively. The idea goes back to checkpointing in reverse-mode differentiation
(Griewank 1992). Chen et al. brought it to deep learning frameworks.

*Implementation:* :func:`~generativeaikit.neural.systems.history.checkpointed_backward` on a
64-layer tanh network, counting stored activations and layer calls and checking that
the gradients equal ordinary backpropagation. The paper rewrote MXNet's computation
graph; memory here is counted in activations, not bytes.

*References:* T. Chen, B. Xu, C. Zhang and C. Guestrin, "Training deep nets with
sublinear memory cost", arXiv:1604.06174, 2016.

.. minigallery:: ../../examples/neural/deep/plot_18_checkpointing.py

2017 -- AdamW: decoupled weight decay (Loshchilov and Hutter)
-------------------------------------------------------------

Ilya Loshchilov and Frank Hutter observed that L2 regularization and weight decay are
the same for SGD but not for Adam. Inside Adam, the L2 gradient :math:`\lambda\theta`
is divided by :math:`\sqrt{\hat v_t}` like every other gradient, so the effective decay
of each weight depends on its gradient history. AdamW applies the decay outside the
adaptive step:

.. math::

    \theta_t = \theta_{t-1}
    - \eta \Big(\frac{\hat m_t}{\sqrt{\hat v_t} + \epsilon} + \lambda\,\theta_{t-1}\Big).

The decay then acts at the rate :math:`\lambda`, independently of the learning-rate
adaptation. AdamW is the optimizer of nearly every Transformer since.

*Implementation:* :class:`~generativeaikit.neural.AdamW` against :class:`~generativeaikit.neural.Adam`
with ``weight_decay`` on a weight that the loss ignores, and on a 2-32-32-2 network on
two spirals over a range of :math:`\lambda`. The paper also decoupled the schedule
multiplier and tested on CIFAR-10 and ImageNet32.

*References:* I. Loshchilov and F. Hutter, "Decoupled weight decay regularization",
arXiv:1711.05101, 2017; *ICLR*, 2019.

.. minigallery:: ../../examples/neural/deep/plot_19_adamw.py
