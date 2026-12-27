# S22: framework bridge

Needs S20. Read `CLAUDE.md`, then D2 in `PLAN.md`: these pages are the one
exception to the NumPy-only rule.

1. Write `docs/source/frameworks/`: an index and six pages, each with the kit's
   version beside its framework equivalent and a comparison of the numbers:
   `autodiff` and `training_loop` (PyTorch and JAX), `attention`, `gpt_block` and
   `diffusion_step` (PyTorch), `per_example_gradients` (JAX `vmap`).
2. Use `.. code-block:: pycon`, so that neither `make html` nor `make doctest`
   runs the snippets. Copy the kit's weights across instead of matching seeds.
3. Run them in `.github/workflows/frameworks.yml`, which nothing depends on and
   which installs the frameworks itself. Locally, use a throwaway environment:
   `python -m doctest docs/source/frameworks/*.rst`.
4. Do not touch the package, its dependencies or its extras.

Tick `ROADMAP.md` and add a progress note to `PLAN.md`. Do not run git.
