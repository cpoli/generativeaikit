"""Regenerate the homepage's per-subpackage teaser figures.

    python docs/make_readme_subpackage_figures.py                  # all subpackages
    python docs/make_readme_subpackage_figures.py ngrams diffusion  # just these
    python docs/make_readme_subpackage_figures.py --dump DIR plot_06_ddpm  # one example's panels

Each teaser is three panels side by side, each cropped from a figure that a gallery
example draws, so every panel on the homepage is reproduced by a gallery experiment.
The examples run headless (Agg) in a fresh namespace; each takes under 30 s (D6).
Writes docs/source/_static/images/readme_<subpackage>.png, and readme_hero.png from
HERO.
"""

from __future__ import annotations

import io
import os
import runpy
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
EXAMPLES = ROOT / "examples"
OUT_DIR = Path(__file__).resolve().parent / "source" / "_static" / "images"

# subpackage -> three (example stem, figure number, axes index) panels.
PANELS: dict[str, list[tuple[str, int, int]]] = {
    "neural": [
        ("plot_05_xor", 0, 0),
        ("plot_08_universal_approximation", 0, 4),
        ("plot_16_resnet", 0, 0),
    ],
    "ngrams": [
        ("plot_03_zipf_law", 0, 0),
        ("plot_04_shannon_entropy", 0, 0),
        ("plot_12_kneser_ney", 0, 1),
    ],
    "tokens": [
        ("plot_03_sennrich_bpe", 1, 0),
        ("plot_05_analogies", 0, 0),
        ("plot_10_blt_patches", 1, 0),
    ],
    "attention": [
        ("plot_03_scaled_dot_product", 0, 0),
        ("plot_07_rotary_embeddings", 0, 0),
        ("plot_17_attention_sinks", 0, 0),
    ],
    "recurrent": [
        ("plot_01_hopfield", 0, 0),
        ("plot_06_lstm", 0, 1),
        ("plot_16_mamba", 0, 0),
    ],
    "autoencoders": [
        ("plot_09_variational_autoencoder", 0, 2),
        ("plot_13_vq_vae", 0, 3),
        ("plot_15_masked_autoencoder", 0, 2),
    ],
    "adversarial": [
        ("plot_02_gan", 0, 2),
        ("plot_07_unrolled_gan", 0, 2),
        ("plot_16_stylegan", 0, 1),
    ],
    "flows": [
        ("plot_05_realnvp", 0, 0),
        ("plot_14_flow_matching", 0, 0),
        ("plot_15_rectified_flow", 0, 2),
    ],
    "diffusion": [
        ("plot_06_ddpm", 0, 3),
        ("plot_08_score_sde", 0, 0),
        ("plot_13_cfg", 0, 3),
    ],
    "multimodal": [
        ("plot_10_clip", 0, 0),
        ("plot_09_vit", 0, 1),
        ("plot_05_wavenet", 0, 0),
    ],
    "pretraining": [
        ("plot_07_masked_lm", 1, 0),
        ("plot_15_wsd", 0, 1),
        ("plot_11_mup", 0, 1),
    ],
    "scaling": [
        ("plot_05_kaplan", 0, 0),
        ("plot_09_chinchilla", 0, 0),
        ("plot_04_double_descent", 0, 0),
    ],
    "alignment": [
        ("plot_01_bradley_terry", 0, 0),
        ("plot_09_overoptimization", 0, 0),
        ("plot_09_overoptimization", 0, 1),
    ],
    "decoding": [
        ("plot_03_nucleus", 0, 1),
        ("plot_07_beam_search", 0, 0),
        ("plot_15_watermark", 0, 0),
    ],
    "efficiency": [
        ("plot_21_bitnet", 0, 0),
        ("plot_14_flash_attention", 0, 0),
        ("plot_11_lora", 0, 0),
    ],
    "reasoning": [
        ("plot_05_chain_of_thought", 0, 0),
        ("plot_07_self_consistency", 0, 0),
        ("plot_01_uct", 0, 1),
    ],
    "tools": [
        ("plot_02_bm25", 0, 0),
        ("plot_06_hnsw", 0, 0),
        ("plot_16_lost_in_the_middle", 0, 0),
    ],
    "interpretability": [
        ("plot_11_induction_heads", 0, 2),
        ("plot_13_superposition", 0, 3),
        ("plot_16_grokking", 0, 0),
    ],
    "evaluation": [
        ("plot_07_calibration", 0, 0),
        ("plot_03_elo", 0, 0),
        ("plot_09_prd", 0, 0),
    ],
}

HERO: list[tuple[str, int, int]] = [
    ("plot_06_ddpm", 0, 3),
    ("plot_11_induction_heads", 0, 2),
    ("plot_16_grokking", 0, 0),
]


def _find(stem: str) -> Path:
    (path,) = EXAMPLES.rglob(f"{stem}.py")
    return path


def _run(stem: str) -> list[plt.Figure]:
    """Execute one gallery example and return its open figures in creation order."""
    plt.close("all")
    path = _find(stem)
    cwd = os.getcwd()
    os.chdir(path.parent)
    try:
        runpy.run_path(str(path), run_name="__main__")
    finally:
        os.chdir(cwd)
    return [plt.figure(n) for n in plt.get_fignums()]


def _crop(fig: plt.Figure, ax_index: int, dpi: int = 150) -> np.ndarray:
    """Render one axes of ``fig`` (with its labels, title and colorbar-free) as RGBA."""
    fig.canvas.draw()
    axes = [ax for ax in fig.axes if ax.get_label() != "<colorbar>"]
    ax = axes[ax_index]
    bbox = ax.get_tightbbox(fig.canvas.get_renderer()).expanded(1.02, 1.02)
    bbox = bbox.transformed(fig.dpi_scale_trans.inverted())
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches=bbox)
    buf.seek(0)
    return plt.imread(buf)


def _panels(spec: list[tuple[str, int, int]]) -> list[np.ndarray]:
    cache: dict[str, list[plt.Figure]] = {}
    images = []
    for stem, fig_no, ax_index in spec:
        if stem not in cache:
            cache[stem] = _run(stem)
        images.append(_crop(cache[stem][fig_no], ax_index))
    plt.close("all")
    return images


def _strip(images: list[np.ndarray], out: Path) -> None:
    """Lay the panels side by side at the same height, like physicskit's teasers."""
    widths = [im.shape[1] / im.shape[0] for im in images]
    fig = plt.figure(figsize=(15, 15 / sum(widths) + 0.1))
    gs = fig.add_gridspec(1, len(images), width_ratios=widths, wspace=0.03)
    for k, im in enumerate(images):
        ax = fig.add_subplot(gs[k])
        ax.imshow(im, interpolation="lanczos")
        ax.set_axis_off()
    fig.subplots_adjust(left=0.005, right=0.995, top=0.995, bottom=0.005)
    fig.savefig(out, dpi=110)
    plt.close(fig)
    print(f"wrote {out}")


def dump(directory: Path, stem: str) -> None:
    """Save every axes of every figure of one example, to choose panels."""
    directory.mkdir(parents=True, exist_ok=True)
    for f, fig in enumerate(_run(stem)):
        n = len([ax for ax in fig.axes if ax.get_label() != "<colorbar>"])
        for a in range(n):
            plt.imsave(directory / f"{stem}__{f}_{a}.png", _crop(fig, a, dpi=60))
    plt.close("all")


def main(argv: list[str]) -> None:
    if argv[:1] == ["--dump"]:
        for stem in argv[2:]:
            dump(Path(argv[1]), stem)
        return
    for name in argv or [*PANELS, "hero"]:
        spec = HERO if name == "hero" else PANELS[name]
        _strip(_panels(spec), OUT_DIR / f"readme_{name}.png")


if __name__ == "__main__":
    np.seterr(all="ignore")
    main(sys.argv[1:])
