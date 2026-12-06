# Security Policy

generativeaikit is **teaching software**. Its models are tiny, trained from scratch in
NumPy, and run entirely offline: no model APIs, no downloaded weights, no
network access. Their outputs are not fluent, safe or reliable, and the
alignment, evaluation and tool-use experiments are simulations of mechanisms,
not safeguards. These are documented model boundaries, not vulnerabilities.

## Scope rule for contributions

The package must never:

- call a model API, download weights or data, or open a network connection;
- execute model output as code, or let a simulated tool reach the real file
  system, shell or network (tools are a calculator, a key-value store, a toy
  database and a gridworld, all in-process);
- ship real personal data, faces, or scraped text beyond the bundled
  public-domain Shakespeare corpus.

Pull requests that cross this line are closed, whatever their teaching value.

## What counts as a vulnerability here

- A bug that makes an experiment teach something false, for example a
  gradient that disagrees with finite differences, or a scaling curve fitted
  to the wrong quantity.
- Code execution from loading a checkpoint or dataset (checkpoints are loaded
  with `allow_pickle=False`).
- Any code path that reaches the network, or the file system outside the
  package data and a temporary directory.

## Reporting a Vulnerability

Please **do not open a public GitHub issue**. Instead, use GitHub's private
vulnerability reporting:

1. Go to the repository's **Security** tab.
2. Click **Report a vulnerability**.

If that's not available, open an issue asking a maintainer to contact you
privately, without describing the vulnerability itself.

## Supported Versions

Only the latest released version on PyPI is supported with fixes.
