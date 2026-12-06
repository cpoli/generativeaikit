# Checkpoint scripts

One script per domain, `scripts/checkpoints/<domain>.py`, defining

```python
def build(seed: int) -> dict[str, dict[str, np.ndarray]]:
    """Train the domain's models; return {slug: {array name: array}}."""
```

`python scripts/make_checkpoints.py [<domain> ...]` runs them and writes each
`generativeaikit/_checkpoints/<domain>_<slug>.npz`, recording the seed and the generativeaikit
version. Each file is at most 1 MB, all of them at most 5 MB (PLAN.md D7).
Files starting with `_` are helpers, not scripts.
