"""Sphinx configuration for generativeaikit."""

import os
import re
import sys
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _dist_version
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def _release():
    """Installed distribution version, falling back to generativeaikit/__init__.py.

    The metadata lookup only succeeds when generativeaikit is installed, so a docs
    build from a fresh clone would otherwise die with PackageNotFoundError.
    """
    try:
        return _dist_version("generativeaikit")
    except PackageNotFoundError:
        init = Path(__file__).resolve().parents[2] / "generativeaikit" / "__init__.py"
        return re.search(r'^__version__\s*=\s*"([^"]+)"', init.read_text(), re.M).group(1)


project = "generativeaikit"
author = "Charles Poli"
copyright = "2026, Charles Poli"
release = _release()
del _release

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",  # NumPy-style docstrings
    "sphinx.ext.mathjax",
    "sphinx.ext.doctest",
    "sphinx.ext.viewcode",
    "sphinx.ext.intersphinx",
    "myst_parser",
    "sphinx_gallery.gen_gallery",
    "sphinx_design",
    "sphinx_sitemap",
    "sphinxext.opengraph",
]

exclude_patterns = ["_build", "Thumbs.db", ".DS_Store", "api/gallery/**/*.ipynb"]

napoleon_google_docstring = False
napoleon_numpy_docstring = True
napoleon_use_ivar = True
napoleon_preprocess_types = True
# Domain sessions add their own result types here, one line each, sorted.
napoleon_type_aliases = {
    "iterable": "collections.abc.Iterable",
    "sequence": "collections.abc.Sequence",
    "mapping": "collections.abc.Mapping",
    "callable": "collections.abc.Callable",
    "collection": "collections.abc.Collection",
    "Mapping": "collections.abc.Mapping",
    "hashable": "collections.abc.Hashable",
    "ndarray": "numpy.ndarray",
    "array_like": ":term:`numpy:array_like`",
    "UnigramTokenizer": "generativeaikit.tokens.systems.unigram.UnigramTokenizer",
    "BPETokenizer": "generativeaikit.tokens.systems.bpe.BPETokenizer",
}

autodoc_default_options = {
    "members": True,
    "undoc-members": False,
    "show-inheritance": True,
}
autodoc_typehints = "description"
autodoc_member_order = "bysource"

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "matplotlib": ("https://matplotlib.org/stable/", None),
}

# Every cross-reference must resolve: a broken link is a build error.
nitpicky = True
# sphinx_gallery_conf holds a function-free dict, but keep the cache warning quiet.
suppress_warnings = ["config.cache"]
# Every type in the docstrings resolves through napoleon_type_aliases above or
# intersphinx, so nothing is ignored. A type alias documented as a module
# attribute rather than a class would go here as ("py:class", "<full.path>").
nitpick_ignore: list[tuple[str, str]] = [
    # neural (S01c): NumPy typing aliases and scalar types that autodoc expands from
    # annotations, which numpy's inventory documents as attributes, not classes; the
    # engine's Rng alias; the private base of no_grad; refs with no inventory entry.
    ("py:class", "Array"),
    ("py:class", "Rng"),
    ("py:class", "k"),
    ("py:class", "generativeaikit.neural.core.tensor._GradMode"),
    ("py:class", "numpy._typing._array_like.ArrayLike"),
    ("py:class", "numpy._typing._array_like.NDArray"),
    ("py:class", "numpy._typing._dtype_like.DTypeLike"),
    ("py:class", "numpy.complex128"),  # adversarial: GameTrajectory.eigenvalues
    ("py:class", "numpy.float64"),
    ("py:class", "numpy.int64"),
    ("py:data", "generativeaikit.constants.DEFAULT_DTYPE"),
    ("py:func", "numpy.add.at"),
    (
        "py:class",
        "generativeaikit.multimodal.systems.captioning._Captioner",
    ),  # multimodal: private base
    ("py:class", "generativeaikit.multimodal.utils.lm.M"),  # multimodal: freeze TypeVar
    ("py:class", "generativeaikit.efficiency.utils.lm.M"),  # efficiency: copy_model TypeVar
    ("py:class", "Parametrization"),  # pretraining: mup Literal alias
    (
        "py:class",
        "generativeaikit.datasets.text.CharTokenizer",
    ),  # pretraining: not in the datasets API
    ("py:class", "FloatArray"),  # interpretability: core.base array alias
    ("py:class", "generativeaikit.datasets.recall.RecallTask"),  # tools: not in the datasets API
    ("py:class", "generativeaikit.flows.systems.coupling._Coupling"),  # flows: private base
    (
        "py:class",
        "generativeaikit.flows.systems.autoregressive._Autoregressive",
    ),  # flows: private base
]

source_suffix = {
    ".rst": "restructuredtext",
    ".md": "markdown",
}

# Single source of truth for the subpackages, in PLAN.md D9 order. Every card
# grid (homepage, api, examples, history, exercises and the per-subpackage hub
# pages) and the cross-link strip atop each domain page is generated from this
# table by _generate_subpackage_docs() below. A domain session edits only its
# own row (summary, hero), never the order.
SUBPACKAGES = [
    {
        "name": "neural",
        "category": "Foundations",
        "title": "Neural networks",
        "summary": "Tape-based autodiff, layers, optimizers, a seeded training loop and a "
        "reference TinyGPT: the engine every other domain trains with.",
        "hero": "",
    },
    {
        "name": "ngrams",
        "category": "Foundations",
        "title": "N-gram language models",
        "summary": "Markov chains of letters and words, smoothing and back-off, perplexity, "
        "and the count-based models that came before neural ones.",
        "hero": "",
    },
    {
        "name": "tokens",
        "category": "Foundations",
        "title": "Tokenization",
        "summary": "Characters, words, byte-pair encoding, WordPiece and unigram tokenizers, "
        "and word embeddings learned from co-occurrence.",
        "hero": "",
    },
    {
        "name": "attention",
        "category": "Architectures",
        "title": "Attention and transformers",
        "summary": "Additive and dot-product attention, multi-head self-attention, positional "
        "encodings and the transformer block, built up piece by piece.",
        "hero": "",
    },
    {
        "name": "recurrent",
        "category": "Architectures",
        "title": "Recurrent networks",
        "summary": "Elman networks, backpropagation through time, vanishing gradients, LSTMs, "
        "GRUs, sequence-to-sequence models and state-space layers.",
        "hero": "",
    },
    {
        "name": "autoencoders",
        "category": "Generative models",
        "title": "Autoencoders",
        "summary": "Linear and deep autoencoders, variational autoencoders and the "
        "reparameterization trick, and discrete latent codes.",
        "hero": "",
    },
    {
        "name": "adversarial",
        "category": "Generative models",
        "title": "Adversarial networks",
        "summary": "Generative adversarial networks on toy distributions, mode collapse, "
        "Wasserstein critics and conditional generators.",
        "hero": "",
    },
    {
        "name": "flows",
        "category": "Generative models",
        "title": "Normalizing flows",
        "summary": "Change of variables, coupling and autoregressive flows, exact likelihoods, "
        "and continuous flows trained by flow matching.",
        "hero": "",
    },
    {
        "name": "diffusion",
        "category": "Generative models",
        "title": "Diffusion models",
        "summary": "Score matching, DDPM, DDIM and SDE samplers, guidance, fast samplers, "
        "latent diffusion and DiT on exact 2D scores and shapes, and diffusion LMs on Dyck.",
        "hero": "",
    },
    {
        "name": "multimodal",
        "category": "Generative models",
        "title": "Multimodal models",
        "summary": "Contrastive image-text pairs, captioning, vision transformers on patches, "
        "and text-conditioned generation of synthetic shapes.",
        "hero": "",
    },
    {
        "name": "pretraining",
        "category": "Training",
        "title": "Pretraining",
        "summary": "Next-token and masked objectives, learning-rate schedules, data mixtures "
        "and the training curves of tiny language models.",
        "hero": "",
    },
    {
        "name": "scaling",
        "category": "Training",
        "title": "Scaling laws",
        "summary": "Power laws in parameters, data and compute, compute-optimal allocation, "
        "and the curves fitted from sweeps of tiny models.",
        "hero": "",
    },
    {
        "name": "alignment",
        "category": "Training",
        "title": "Alignment",
        "summary": "Supervised fine-tuning, reward models from preferences, RLHF with policy "
        "gradients, direct preference optimization, and RL from verifiable rewards.",
        "hero": "",
    },
    {
        "name": "decoding",
        "category": "Inference and use",
        "title": "Decoding",
        "summary": "Greedy and beam search, temperature, top-k and nucleus sampling, and "
        "constrained generation from a trained model.",
        "hero": "",
    },
    {
        "name": "efficiency",
        "category": "Inference and use",
        "title": "Efficiency",
        "summary": "Pruning, quantization from int8 to ternary, distillation, mixtures of "
        "experts, LoRA, FlashAttention and KV-cache serving, measured on a tiny GPT.",
        "hero": "",
    },
    {
        "name": "reasoning",
        "category": "Inference and use",
        "title": "Reasoning",
        "summary": "Scratchpads and chain of thought, self-consistency, search over "
        "intermediate steps and verifiers, on synthetic arithmetic and puzzles.",
        "hero": "",
    },
    {
        "name": "tools",
        "category": "Inference and use",
        "title": "Tool use and agents",
        "summary": "Retrieval, simulated calculators, key-value stores and toy databases, and "
        "agent loops acting in a gridworld, all offline.",
        "hero": "",
    },
    {
        "name": "interpretability",
        "category": "Understanding",
        "title": "Interpretability",
        "summary": "Probes, attention patterns, induction heads, activation patching, "
        "superposition and sparse dictionaries in tiny transformers.",
        "hero": "",
    },
    {
        "name": "evaluation",
        "category": "Understanding",
        "title": "Evaluation",
        "summary": "Perplexity and calibration, benchmark construction, contamination, "
        "model-graded scoring and the statistics of comparing models.",
        "hero": "",
    },
]

for _s in SUBPACKAGES:
    _s["history_doc"] = f"{_s['name']}_breakthroughs"
    _s["examples_doc"] = f"api/gallery/{_s['name']}/index"
del _s

_CATEGORY_ORDER = [
    "Foundations",
    "Architectures",
    "Generative models",
    "Training",
    "Inference and use",
    "Understanding",
]
_GALLERY_SUBPACKAGES = [s["name"] for s in SUBPACKAGES]
# GENERATIVEAIKIT_GALLERY=<name> executes only that domain's examples; the others are
# still rendered (so every page and cross-reference resolves) but not run.
# Unset, every example runs (cached results are reused, see docs.yml).
_GALLERY_ONLY = os.environ.get("GENERATIVEAIKIT_GALLERY", "")
_GALLERY_PATTERN = rf"examples/{re.escape(_GALLERY_ONLY)}/.*plot_" if _GALLERY_ONLY else r"/plot_"

sphinx_gallery_conf = {
    "examples_dirs": [f"../../examples/{name}" for name in _GALLERY_SUBPACKAGES],
    "gallery_dirs": [f"api/gallery/{name}" for name in _GALLERY_SUBPACKAGES],
    "filename_pattern": _GALLERY_PATTERN,
    "download_all_examples": True,
    "within_subsection_order": "FileNameSortKey",
    "remove_config_comments": True,
    "abort_on_example_error": True,
    "image_scrapers": ("matplotlib",),
    "capture_repr": (),
    # Lets ".. minigallery::" (used throughout docs/source/history/) resolve.
    "backreferences_dir": "gen_modules/backreferences",
    "doc_module": ("generativeaikit",),
    # Run the examples in one worker process per core; GENERATIVEAIKIT_GALLERY_JOBS=1
    # runs them one at a time in the Sphinx process instead.
    "parallel": int(os.environ.get("GENERATIVEAIKIT_GALLERY_JOBS", os.cpu_count() or 1)),
}

doctest_global_setup = "import numpy as np\nimport generativeaikit"
# Docstring examples use their module's namespace and are tested by
# `pytest --doctest-modules`; `make doctest` runs only `.. doctest::` blocks.
doctest_test_doctest_blocks = ""

html_theme = "pydata_sphinx_theme"

# Search-engine metadata: sphinx-sitemap writes sitemap.xml with absolute
# URLs from html_baseurl, and sphinxext-opengraph adds a <meta
# name="description"> plus og:* link-preview tags from each page's text.
# html_baseurl also gives every page a <link rel="canonical">.
html_baseurl = "https://cpoli.github.io/generativeaikit/"
sitemap_url_scheme = "{link}"
sitemap_excludes = [
    "search.html",
    "genindex.html",
    "py-modindex.html",
    "*sg_execution_times.html",
    "_modules/*",
    # Include-only fragments (card grids, nav strips), not standalone pages.
    "_generated/grid_*",
    "_generated/vars.html",
    "_generated/nav/*",
]
ogp_site_url = html_baseurl
ogp_site_name = project
ogp_social_cards = {"enable": False}

# Page-view counts with GoatCounter (no cookies, no personal data). One
# site, cpoli.goatcounter.com, covers every cpoli.github.io project; the
# URL path tells the kits apart.
html_js_files = [
    (
        "https://gc.zgo.at/count.js",
        {"async": "async", "data-goatcounter": "https://cpoli.goatcounter.com/count"},
    ),
]
html_title = "generativeaikit"
html_theme_options = {
    "github_url": "https://github.com/cpoli/generativeaikit",
    "icon_links": [
        {
            "name": "Charles Poli",
            "url": "https://cpoli.github.io/",
            "icon": "fa-solid fa-user",
            "type": "fontawesome",
        },
    ],
    "navbar_end": ["theme-switcher", "navbar-icon-links"],
    "show_toc_level": 2,
    "navigation_with_keys": True,
    "navigation_depth": 2,
}
html_static_path = ["_static"]
html_css_files = ["custom.css"]


def _card(link, summary, link_title):
    """One sphinx-design grid-item-card, indented for a ``.. grid::`` block."""
    return (
        f"   .. grid-item-card:: {link_title}\n"
        f"      :link: {link}\n"
        "      :link-type: doc\n\n"
        f"      {summary}\n\n"
    )


def _grid(cards):
    return ".. grid:: 1 2 3 3\n   :gutter: 2\n\n" + "".join(cards)


def _grouped_grid(link_fn):
    """A ``.. grid::`` per category, each preceded by a rubric heading."""
    parts = []
    for category in _CATEGORY_ORDER:
        members = [s for s in SUBPACKAGES if s["category"] == category]
        parts.append(f".. rubric:: {category}\n\n")
        parts.append(_grid([_card(link_fn(s), s["summary"], s["title"]) for s in members]))
        parts.append("\n")
    return "".join(parts)


def _write(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def _generate_subpackage_docs(app):
    """Generate the card grids, per-subpackage hub pages, and cross-link strips.

    Runs at "builder-inited", before Sphinx reads any source file that
    includes them. Everything lands under _generated/ (gitignored), since it
    is entirely derived from SUBPACKAGES.
    """
    out = Path(app.srcdir) / "_generated"
    _write(out / "vars.rst", f".. |num_subpackages| replace:: {len(SUBPACKAGES)}\n")
    _write(out / "grid_api.rst", _grouped_grid(lambda s: f"/api/{s['name']}"))
    _write(out / "grid_examples.rst", _grouped_grid(lambda s: f"/{s['examples_doc']}"))
    _write(out / "grid_history.rst", _grouped_grid(lambda s: f"/history/{s['history_doc']}"))
    _write(out / "grid_exercises.rst", _grouped_grid(lambda s: f"/exercises/{s['name']}"))
    _write(out / "grid_hub.rst", _grouped_grid(lambda s: f"/_generated/subpackages/{s['name']}"))

    for s in SUBPACKAGES:
        name = s["name"]
        title = f"generativeaikit.{name}: {s['title']}"
        hero = f".. image:: /{s['hero']}\n   :align: center\n\n" if s["hero"] else ""
        cards = _grid(
            [
                _card(
                    f"/history/{s['history_doc']}",
                    "The breakthroughs behind this subpackage, linked to the implementation.",
                    "History",
                ),
                _card(f"/{s['examples_doc']}", "The runnable example gallery.", "Examples"),
                _card(f"/exercises/{name}", "Exercises with worked solutions.", "Exercises"),
                _card(f"/api/{name}", "Every public class and function.", "API reference"),
            ]
        )
        _write(
            out / "subpackages" / f"{name}.rst",
            f"{title}\n{'=' * len(title)}\n\n{hero}{s['summary']}\n\n{cards}",
        )

        links = [
            f":doc:`generativeaikit.{name} hub </_generated/subpackages/{name}>`",
            f":doc:`History </history/{s['history_doc']}>`",
            f":doc:`Examples </{s['examples_doc']}>`",
            f":doc:`Exercises </exercises/{name}>`",
            f":doc:`API reference </api/{name}>`",
        ]
        _write(
            out / "nav" / f"{name}.rst", f".. container:: subpkg-nav\n\n   {' · '.join(links)}\n"
        )


def _resolve_reexport(app, env, node, contnode):
    """Resolve a py ref to a re-exported or unqualified generativeaikit name at its documented path.

    Objects are documented where they are defined (``generativeaikit.neural.core.tensor.Tensor``),
    but docstrings refer to them as ``generativeaikit.neural.Tensor`` or bare ``Tensor``. Bare
    names are looked up in the current module and then each parent package.
    """
    import importlib

    if node.get("refdomain") != "py":
        return None
    target = node["reftarget"]
    module = node.get("py:module") or ""
    parts = module.split(".") if module else []
    candidates = [target] if target.startswith("generativeaikit.") else []
    candidates += [".".join(parts[:i] + [target]) for i in range(len(parts), 0, -1)]
    for cand in candidates:
        path = cand.split(".")
        for i in range(len(path) - 1, 0, -1):
            try:
                obj = importlib.import_module(".".join(path[:i]))
            except ImportError:
                continue
            try:
                for attr in path[i:]:
                    obj = getattr(obj, attr)
            except AttributeError:
                break
            mod = getattr(obj, "__module__", None)
            qual = getattr(obj, "__qualname__", None)
            if isinstance(mod, str) and isinstance(qual, str) and mod.startswith("generativeaikit"):
                full = f"{mod}.{qual}"
                if full != target:
                    py = env.get_domain("py")
                    return py.resolve_xref(
                        env, node["refdoc"], app.builder, node["reftype"], full, node, contnode
                    ) or py.resolve_xref(
                        env, node["refdoc"], app.builder, "obj", full, node, contnode
                    )
            break
    return None


def setup(app):
    app.connect("builder-inited", _generate_subpackage_docs)
    app.connect("missing-reference", _resolve_reexport)
