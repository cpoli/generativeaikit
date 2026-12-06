import numpy as np
import pytest

from generativeaikit import neural
from generativeaikit.tools import (
    RETRO,
    ChunkedCrossAttention,
    ChunkIndex,
    Datastore,
    build_chunk_index,
    build_datastore,
    chunk_embed,
    interpolation_curve,
    knn_probs,
    next_token_states,
    rag_inputs,
    rag_marginal,
    retrieve_chunks,
    target_logprobs,
    train_masked_lm,
    windows,
)
from generativeaikit.tools.utils import hidden_states


@pytest.fixture(scope="module")
def gpt():
    return neural.TinyGPT(12, 8, 1, 2, 8, seed=0)


def test_windows_stride_and_limit():
    w = windows(np.arange(20), 5, 5, max_windows=2)
    assert w.tolist() == [[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]]


def test_next_token_states_match_the_model(gpt):
    ids = np.random.default_rng(0).integers(12, size=41)
    h, p, y = next_token_states(gpt, ids, 8)
    w = windows(ids, 9, 8)
    with neural.no_grad():
        ref = neural.softmax(gpt(w[:, :-1])).data.reshape(-1, 12)
    assert np.allclose(p, ref)
    assert np.allclose(h, hidden_states(gpt, w[:, :-1]).reshape(-1, 8))
    assert y.tolist() == w[:, 1:].ravel().tolist()


def test_leaked_datastore_gives_perplexity_one(gpt):
    """With the evaluation text itself in the store, the 1-NN is the true next token.

    Keys are causal, so windows that open with distinct tokens never share a key.
    """
    ids = np.random.default_rng(1).integers(12, size=41)
    ids[:40:8] = np.arange(5)
    store = build_datastore(gpt, ids, 8)
    assert isinstance(store, Datastore) and len(store) == 40
    h, p, y = next_token_states(gpt, ids, 8)
    pk = knn_probs(store, h, 12, k=1, chunk=7)
    curve = interpolation_curve(p, pk, y, np.array([0.0, 1.0]))
    lm_ppl = np.exp(-np.mean(np.log(p[np.arange(len(y)), y])))
    assert abs(curve.perplexity[0] - lm_ppl) < 1e-10
    assert abs(curve.perplexity[1] - 1.0) < 1e-10


def test_knn_probs_closed_form_and_large_k():
    store = Datastore(np.array([[0.0], [1.0], [3.0]]), np.array([0, 1, 1]))
    p = knn_probs(store, np.array([[0.0]]), 2, k=10, temperature=2.0)
    w = np.exp(-np.array([0.0, 1.0, 9.0]) / 2)
    assert np.allclose(p[0], [w[0] / w.sum(), (w[1] + w[2]) / w.sum()])


def test_chunk_embed_is_unit_and_order_sensitive():
    v = chunk_embed(np.array([[1, 2, 3, 4], [4, 3, 2, 1]]), dim=512)
    assert np.allclose(np.linalg.norm(v, axis=1), 1.0)
    assert abs(v[0] @ v[1]) < 0.9


def test_chunk_index_neighbours_and_retrieval():
    ids = np.random.default_rng(2).integers(30, size=100)
    idx = build_chunk_index(ids, chunk=10, dim=512)
    assert isinstance(idx, ChunkIndex) and len(idx) == 9
    assert idx.neighbours([[3]]).tolist() == [[ids[30:50].tolist()]]
    q = ids[:90].reshape(9, 10)
    got, scores = retrieve_chunks(idx, q, k=1)
    assert got[:, 0].tolist() == list(range(9))
    assert np.allclose(scores, 1.0)
    got, _ = retrieve_chunks(idx, q, k=20, exclude=np.arange(9))
    assert got.shape == (9, 9)
    assert all(abs(j - i) > 1 for i, row in enumerate(got[:, :6]) for j in row)
    with pytest.raises(ValueError, match="two chunks"):
        build_chunk_index(ids[:15], chunk=10)


def test_rag_inputs_score_only_the_target():
    z, x, t = np.full((1, 4), 7), np.array([[1, 2]]), np.array([[3, 4]])
    inp, tgt = rag_inputs(z, x, t)
    assert inp.tolist() == [[7, 7, 7, 7, 1, 2, 3]]
    assert tgt.tolist() == [[-1, -1, -1, -1, -1, 3, 4]]


def test_target_logprobs_and_training():
    x = np.tile(np.array([[1, 2]]), (8, 1))
    t = np.tile(np.array([[3, 4]]), (8, 1))
    inp, tgt = rag_inputs(None, x, t)
    model = train_masked_lm(inp, tgt, 6, 60, d_model=8, n_layers=1, n_heads=2, batch=4, lr=3e-2)
    lp = target_logprobs(model, inp, tgt, chunk=3)
    assert lp.shape == (8, 2)
    with neural.no_grad():
        full = neural.log_softmax(model(inp)).data
    assert np.allclose(lp[:, 0], full[:, 1, 3]) and np.allclose(lp[:, 1], full[:, 2, 4])
    assert lp.mean() > np.log(0.9)
    tuned = train_masked_lm(inp, tgt, 6, 5, lr=1e-3, model=model)
    assert tuned is model
    assert abs(target_logprobs(tuned, inp, tgt).mean() - lp.mean()) < 0.1


def test_rag_marginal_modes():
    rng = np.random.default_rng(3)
    lp = np.log(rng.uniform(0.1, 1, (5, 1, 4)))
    prior = np.zeros((5, 1))
    assert np.allclose(rag_marginal(lp, prior, "sequence"), lp.sum((1, 2)))
    assert np.allclose(rag_marginal(lp, prior, "token"), lp.sum((1, 2)))
    same = np.repeat(lp, 3, axis=1)
    prior3 = np.full((5, 3), -np.log(3))
    assert np.allclose(rag_marginal(same, prior3, "sequence"), rag_marginal(same, prior3, "token"))
    lp2 = np.log(rng.uniform(0.1, 1, (5, 3, 4)))
    seq = np.log((np.exp(prior3) * np.exp(lp2.sum(-1))).sum(1))
    tok = np.log((np.exp(prior3)[..., None] * np.exp(lp2)).sum(1)).sum(-1)
    assert np.allclose(rag_marginal(lp2, prior3, "sequence"), seq)
    assert np.allclose(rag_marginal(lp2, prior3, "token"), tok)
    with pytest.raises(ValueError, match="mode"):
        rag_marginal(lp2, prior3, "doc")


def test_retro_is_causal_across_chunks():
    model = RETRO(10, 8, 2, 2, context=12, chunk=4, cca_layers=(1,), seed=1)
    rng = np.random.default_rng(4)
    ids = rng.integers(10, size=(2, 12))
    nbrs = rng.integers(10, size=(2, 3, 2, 8))
    with neural.no_grad():
        a = model(ids, nbrs).data
        changed = nbrs.copy()
        changed[:, 1] = (changed[:, 1] + 1) % 10
        b = model(ids, changed).data
        changed[:, 2] = (changed[:, 2] + 1) % 10
        c = model(ids, changed).data
        none = model(ids).data
    assert np.allclose(a[:, :8], b[:, :8]) and not np.allclose(a[:, 8:], b[:, 8:])
    assert np.allclose(b, c)  # neighbours of the last chunk are never read
    assert np.allclose(a[:, :4], none[:, :4])  # chunk 0 only sees the null slot
    assert model.num_parameters() < 25_000


def test_retro_gradcheck_and_errors():
    model = RETRO(5, 4, 1, 1, context=4, chunk=2, cca_layers=(0,), seed=2)
    ids = np.array([[1, 2, 3, 4]])
    nbrs = np.array([[[[1, 0, 2, 3]], [[4, 4, 1, 2]]]])
    cca = model.cca[0]
    assert isinstance(cca, ChunkedCrossAttention)
    x = neural.Tensor(np.random.default_rng(5).normal(size=(1, 4, 4)), requires_grad=True)

    def fn(x):
        return neural.sum(neural.pow(cca(x, model.encode(nbrs)), 2.0))

    assert neural.gradcheck(fn, [x]).passed
    assert neural.gradcheck(lambda n: neural.sum(cca(x, None) * n), [x]).passed
    model(ids, nbrs).sum().backward()
    assert np.abs(model.nbr_pos.weight.grad).sum() > 0
    with pytest.raises(ValueError, match="multiple of chunk"):
        RETRO(5, 4, 1, 1, context=5, chunk=2)
    with pytest.raises(ValueError, match="multiple of chunk"):
        model(np.array([[1, 2, 3]]))
