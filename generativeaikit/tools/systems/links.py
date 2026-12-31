r"""PageRank: ranking pages by who links to them, whatever words they contain.

A surfer follows a random link with probability ``d`` and otherwise jumps to a page drawn
from a teleport distribution ``t``. The rank of a page is the long-run fraction of time
spent there,

.. math::

   r_j = (1 - d)\,t_j + d \sum_i \frac{A_{ij}}{\sum_k A_{ik}}\, r_i .

A link counts for more when the page that gives it is itself well ranked, so a crowd of
unknown pages cannot vote a page to the top as easily as it can raise a count of links.

References
----------
S. Brin and L. Page, "The anatomy of a large-scale hypertextual Web search engine",
*Computer Networks and ISDN Systems* 30(1-7), 107-117, 1998.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation
from generativeaikit.tools.core.base import FloatArray, PageRankResult, WebGraph
from generativeaikit.tools.utils import as_rng

__all__ = ["pagerank", "web_graph"]


def web_graph(
    n: int = 200, out_links: int = 8, farm: int = 0, seed: int | np.random.Generator = 0
) -> WebGraph:
    """A synthetic web whose authors link to good pages more often.

    Each page has a hidden quality drawn from a heavy-tailed distribution and links to
    ``out_links`` distinct pages, chosen with probability proportional to quality. A link
    farm adds ``farm`` pages that nobody links to and that all link to the worst page.

    Parameters
    ----------
    n : int, default 200
        Number of ordinary pages, at least 3.
    out_links : int, default 8
        Links leaving each ordinary page, between 1 and ``n - 2``.
    farm : int, default 0
        Number of farm pages.
    seed : int or numpy.random.Generator, default 0
        Seed of the qualities and the links. The ordinary pages do not depend on ``farm``.

    Returns
    -------
    WebGraph
        The links and the hidden qualities, for ``n + farm`` pages.

    Examples
    --------
    >>> g = web_graph(50, out_links=4, farm=10)
    >>> g.links.shape, g.n_farm, int(g.links[:, g.target].sum()) >= 10
    ((60, 60), 10, True)
    """
    _validation.integer(n, "n", minimum=3)
    _validation.integer(out_links, "out_links", minimum=1)
    _validation.integer(farm, "farm")
    if out_links > n - 2:
        raise ValueError("out_links must be at most n - 2")
    rng = as_rng(seed)
    quality = np.zeros(n + farm)
    quality[:n] = 1 + rng.pareto(1.5, n)
    links = np.zeros((n + farm, n + farm))
    for i in range(n):
        p = quality[:n].copy()
        p[i] = 0
        links[i, rng.choice(n, out_links, replace=False, p=p / p.sum())] = 1
    target = int(np.argmin(quality[:n])) if farm else -1
    if farm:
        links[n:, target] = 1
    return WebGraph(links, quality, target, farm)


def pagerank(
    links: npt.ArrayLike,
    damping: float = 0.85,
    teleport: npt.ArrayLike | None = None,
    tol: float = 1e-12,
    max_iter: int = 1000,
) -> PageRankResult:
    """PageRank by the power method.

    Each iteration shrinks the L1 error by at least the factor ``damping``. The surfer
    leaves a page without links by teleporting.

    Parameters
    ----------
    links : array_like
        Non-negative link weights of shape ``(N, N)``; row ``i`` holds the links that
        leave page ``i``.
    damping : float, default 0.85
        Probability of following a link rather than teleporting, in ``[0, 1)``.
    teleport : array_like, optional
        Non-negative teleport weights of shape ``(N,)``, normalised to sum to 1. Default:
        uniform. Weights on trusted pages only give a personalised or trust-based rank.
    tol : float, default 1e-12
        Stop when the L1 change of an iteration is below this.
    max_iter : int, default 1000
        Largest number of iterations.

    Returns
    -------
    PageRankResult
        The rank of each page and the change at each iteration.

    Examples
    --------
    Two pages link to a third, which links back to the first:

    >>> r = pagerank([[0, 0, 1], [0, 0, 1], [1, 0, 0]])
    >>> r.rank.round(3).tolist()
    [0.464, 0.05, 0.486]
    """
    a = np.asarray(links, dtype=np.float64)
    if a.ndim != 2 or a.shape[0] != a.shape[1] or a.shape[0] == 0:
        raise ValueError("links must be a non-empty square matrix")
    if not np.isfinite(a).all() or (a < 0).any():
        raise ValueError("links must be finite and non-negative")
    _validation.probability(damping, "damping")
    if damping == 1:
        raise ValueError("damping must be below 1")
    _validation.positive(tol, "tol")
    _validation.integer(max_iter, "max_iter", minimum=1)
    n = len(a)
    t: FloatArray = np.ones(n) if teleport is None else np.asarray(teleport, dtype=np.float64)
    if t.shape != (n,) or (t < 0).any() or not 0 < t.sum() < np.inf:
        raise ValueError("teleport must hold one non-negative weight per page, not all zero")
    t = t / t.sum()
    out = a.sum(axis=1)
    dangling = out == 0
    step = a / np.where(dangling, 1, out)[:, None]
    r, residuals = t, []
    for _ in range(max_iter):
        new = (1 - damping) * t + damping * (r @ step + r[dangling].sum() * t)
        residuals.append(float(np.abs(new - r).sum()))
        r = new
        if residuals[-1] < tol:
            break
    return PageRankResult(r, np.array(residuals))
