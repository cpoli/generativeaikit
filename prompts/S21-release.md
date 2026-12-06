# S21: release 0.1.0 (Phase 4)

Only run this once Phase 0 is done (git repo, GitHub, the PyPI trusted publisher
`pypi`, gh-pages, and the Zenodo hook). Read `CLAUDE.md` and the Phases section of
`PLAN.md`.

1. Bump `__version__` and the CITATION.cff `version` to 0.1.0. Write the
   `## [0.1.0] - <date>` CHANGELOG section, one line per subpackage.
2. Replicate every GitHub Actions job locally, as the workflows define them
   (lint, tests on the available Python versions, build and twine, mypy, docs
   HTML and doctest), and fix any failures.
3. Stop and ask before committing, tagging or pushing. After the user tags
   `v0.1.0` and the release workflow runs, watch the runs with `gh run watch`.
4. Once Zenodo has minted it, put the release's own version DOI (not the
   concept DOI) in CITATION.cff and the README.

Add a progress note to `PLAN.md`. Reply in at most 5 lines.
