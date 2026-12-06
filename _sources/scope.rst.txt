Scope and model boundaries
==========================

generativeaikit teaches how language models and generative models work by building
**tiny** ones from scratch. These boundaries hold for every subpackage, and a
change that would cross one is out of scope.

- **NumPy only, from scratch.** The only runtime dependency is NumPy, and
  Matplotlib only for the plotting helpers in each ``visualizers`` module. No
  PyTorch, JAX or scikit-learn, not even as a test oracle: every gradient is
  checked against finite differences instead.
- **Offline and simulated.** Nothing calls a model API, downloads weights, or
  touches the network. The bundled Shakespeare corpus ships inside the package.
  Tools that agents call -- a calculator, a key-value store, a toy database, a
  gridworld -- are simulated in-process. Synthetic images are shapes and
  textures with no faces or personal data.
- **Tiny models.** Unit tests use at most 25,000 parameters and run in under a
  second. Gallery examples use at most about 100,000 parameters and 2,000
  training steps and run in under 30 seconds on a laptop; anything larger loads
  a bundled checkpoint (each at most 1 MB, 5 MB in all) that
  ``scripts/make_checkpoints.py`` regenerates from a recorded seed. At this
  size the models reproduce **mechanisms and qualitative curves** -- a loss
  falling, a scaling law bending, an induction head forming -- **not fluent
  output**.
- **Neighbouring subjects** live in the sibling kits and are cross-linked, not
  copied: optimization, probability, statistics, information theory and linear
  algebra in `mathematicskit <https://cpoli.github.io/mathematicskit/>`__;
  differential privacy in `cybersecuritykit
  <https://cpoli.github.io/cybersecuritykit/>`__; Langevin dynamics and
  statistical mechanics in `physicskit <https://cpoli.github.io/physicskit/>`__;
  time series in `financialkit <https://cpoli.github.io/financialkit/>`__.
