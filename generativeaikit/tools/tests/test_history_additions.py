"""Tests of PageRank, relevance feedback, NTM, cross-encoder, REALM, PAL and prompt injection."""

import numpy as np
import pytest

import generativeaikit
from generativeaikit import neural

tl = generativeaikit.tools


# -- PageRank ---------------------------------------------------------------------------------


def test_pagerank_solves_its_equation_with_dangling_pages():
    links = np.array([[0, 1, 1], [0, 0, 1], [0, 0, 0]])
    r = tl.pagerank(links).rank
    p = np.array([[0, 0.5, 0.5], [0, 0, 1], [1 / 3, 1 / 3, 1 / 3]])
    np.testing.assert_allclose(r, 0.15 / 3 + 0.85 * r @ p, rtol=1e-6)
    assert np.isclose(r.sum(), 1, rtol=1e-6)


def test_link_farm_lifts_the_target_and_trust_undoes_it():
    g = tl.web_graph(200, farm=50)
    plain = tl.pagerank(g.links).rank
    trust = np.zeros(250)
    trust[np.argsort(-g.quality)[:10]] = 1
    trusted = tl.pagerank(g.links, teleport=trust).rank
    before = tl.pagerank(tl.web_graph(200).links).rank

    def place(r):
        return 1 + int((r > r[g.target]).sum())

    assert place(before) > 100
    assert place(plain) < 5
    assert place(trusted) > 100
    np.testing.assert_allclose(trusted[200:], 0, atol=1e-12)


def test_pagerank_stops_at_max_iter():
    assert len(tl.pagerank([[0, 1], [1, 0]], teleport=[1, 0], max_iter=3).residuals) == 3


@pytest.mark.parametrize(
    "call",
    [
        lambda: tl.web_graph(10, out_links=9),
        lambda: tl.pagerank(np.ones((2, 2)), damping=1),
        lambda: tl.pagerank(np.ones((2, 3))),
        lambda: tl.pagerank(-np.ones((2, 2))),
        lambda: tl.pagerank(np.ones((2, 2)), teleport=[1, 1, 1]),
        lambda: tl.pagerank(np.ones((2, 2)), teleport=[0, 0]),
        lambda: tl.pagerank(np.ones((2, 2)), damping=1.5),
    ],
)
def test_pagerank_rejects_bad_input(call):
    with pytest.raises(ValueError):
        call()


# -- Relevance feedback -----------------------------------------------------------------------


def test_rocchio_without_judgements_is_the_scaled_query():
    np.testing.assert_allclose(tl.rocchio([1, 2], [], alpha=2), [2, 4], rtol=1e-6)


def test_feedback_and_hyde_across_the_vocabulary_gap():
    t = tl.vocabulary_gap_task(gap=1.0)
    rel = t.relevant()
    base = tl.precision_at_k(t.queries @ t.documents.T, rel).mean()
    docs = tl.hypothetical_documents(t)
    q = np.array([tl.hyde(a, b) for a, b in zip(t.queries, docs, strict=True)])
    assert base < 0.1
    assert tl.precision_at_k(q @ t.documents.T, rel).mean() > 0.8


def test_precision_leaves_out_documents_already_seen():
    scores, relevant = [[3, 2, 1]], [[True, False, True]]
    np.testing.assert_allclose(tl.precision_at_k(scores, relevant, k=2), [0.5], rtol=1e-6)
    seen = [[True, True, False]]
    np.testing.assert_allclose(tl.precision_at_k(scores, relevant, k=1, seen=seen), [1], rtol=1e-6)


# -- Neural Turing machine --------------------------------------------------------------------


def test_ntm_weights_are_distributions_and_forward_matches_trace():
    m = tl.NeuralTuringMachine(slots=5)
    x, _ = tl.copy_sequences(2, 3)
    tr = m.trace(x)
    assert tr.read.shape == tr.write.shape == (2, 8, 5)
    np.testing.assert_allclose(tr.read.sum(-1), 1, rtol=1e-6)
    np.testing.assert_allclose(tr.write.sum(-1), 1, rtol=1e-6)
    np.testing.assert_allclose(m(x).data, tr.logits, rtol=1e-6)


def test_ntm_gradient_matches_finite_differences():
    m = tl.NeuralTuringMachine(bits=2, slots=4, width=3, hidden=5)
    x, _ = tl.copy_sequences(2, 2, bits=2)
    m.zero_grad()
    neural.mean(m(x) * m(x)).backward()
    w = m.heads.parameters()[0]
    grad = w.grad[0, 3]
    ends = []
    for eps in (1e-5, -2e-5):
        w.data[0, 3] += eps
        ends.append(float(neural.mean(m(x) * m(x)).data))
    assert np.isclose(grad, (ends[0] - ends[1]) / 2e-5, rtol=1e-4, atol=1e-9)


@pytest.mark.parametrize("cls", [tl.NeuralTuringMachine, tl.LSTMCopier])
def test_copy_training_lowers_the_loss(cls):
    model = cls(seed=1)
    x, y = tl.copy_sequences(50, 2, seed=5)

    def loss():
        z = model(x).data[:, -2:]
        return float(np.mean(np.logaddexp(0, z) - z * y))

    before = loss()
    tl.train_copy(model, steps=40, max_length=2)
    assert loss() < before
    assert 0 <= tl.copy_accuracy(model, 2, n=20) <= 1


# -- Cross-encoder ----------------------------------------------------------------------------


def test_each_query_has_exactly_one_answer_in_a_group_of_equal_words():
    t = tl.match_reports(100, seed=3)
    first = (t.passages[None, :, :2] == t.queries[:, None]).all(-1)
    second = (t.passages[None, :, 2:] == t.queries[:, None]).all(-1)
    hit = first | second
    np.testing.assert_array_equal(hit.sum(1), 1)
    np.testing.assert_array_equal(hit.argmax(1), t.targets)
    words = np.sort(t.passages, axis=1)
    np.testing.assert_array_equal((words[None] == words[t.targets][:, None]).all(-1).sum(1), 8)


def test_rerank_sorts_only_the_candidates_it_is_given():
    t = tl.match_reports(20)
    first = tl.sparse_search(tl.build_index(t.corpus), t.query_terms(), k=10)
    out = tl.rerank(tl.train_cross_encoder(steps=2, batch=2), t, first, depth=8)
    np.testing.assert_array_equal(np.sort(out.ids, 1), np.sort(first.ids[:, :8], 1))
    assert (np.diff(out.scores, axis=1) <= 0).all()
    np.testing.assert_array_equal(out.n_scored, 8)
    with pytest.raises(ValueError, match="depth hits"):
        tl.rerank(tl.CrossEncoder(40), t, first, depth=11)


def test_match_reports_needs_enough_players():
    with pytest.raises(ValueError, match="n_groups"):
        tl.match_reports(100, n_players=20)


# -- REALM ------------------------------------------------------------------------------------


def test_document_gain_is_the_gradient_of_the_marginal_likelihood():
    m = tl.RealmModel(n_keys=3)
    values = np.arange(9) % 8
    scores = neural.Tensor(m.log_prior(np.array([4])).data, requires_grad=True)
    like = neural.exp(m.log_likelihood(values)).data[:, values[4]]
    neural.log(neural.sum(neural.softmax(scores) * like)).backward()
    prior = np.exp(m.log_prior(np.array([4])).data[0])
    np.testing.assert_allclose(scores.grad[0], tl.document_gain(prior, like), atol=1e-12)


def test_new_editions_teach_retrieval_and_a_fixed_one_does_not():
    split = np.random.default_rng(0).permutation(64)
    recall = {}
    for editions in (True, False):
        m = tl.RealmModel()
        tl.train_realm(m, split[:48], editions=editions)
        recall[editions] = m.recall(split[48:])
    assert recall[True] > 0.9
    assert recall[False] < 0.3


def test_realm_forward_is_a_distribution():
    out = tl.RealmModel(n_keys=3)(np.arange(4), np.arange(9) % 8)
    np.testing.assert_allclose(np.exp(out.data).sum(1), 1, rtol=1e-6)


# -- Program-aided language models ------------------------------------------------------------


@pytest.mark.parametrize("scale", [1, 1000])
def test_programs_solve_every_problem(scale):
    for p in tl.word_problems(20, steps=5, scale=scale):
        assert tl.run_program(tl.write_program(p.text)) == str(p.answer)


@pytest.mark.parametrize(
    ("program", "message"),
    [
        ("answer = 1 / 0", "error"),
        ("x = 1", "error: no answer"),
        ("print(1)", "error: expected"),
        ("answer = y", "error: unknown name y"),
    ],
)
def test_run_program_reports_mistakes(program, message):
    assert tl.run_program(program).startswith(message)


def test_mental_arithmetic_carries_the_running_total():
    ids = {c: i for i, c in enumerate(tl.TOOL_CHARS)}

    def oracle(tokens):  # completes every sum correctly
        out = np.full((*tokens.shape, len(ids)), -10.0)
        for row, line in enumerate(tokens):
            text = "".join(tl.TOOL_CHARS[i] for i in line)
            for pos in range(len(line)):
                head = text[: pos + 1]
                if "=" in head and "+" in head:
                    a, b = head.split("=")[0].split("+")
                    full = f"{int(a) + int(b)}."
                    done = len(head.split("=")[1])
                    if done < len(full):
                        out[row, pos, ids[full[done]]] = 10
        return neural.Tensor(out)

    p = tl.WordProblem("", (12, 5, 9), 26)
    assert tl.mental_arithmetic(oracle, p) == ("17", "26")


def test_untrained_arithmetic_gives_no_number():
    model = tl.train_arithmetic(20, steps=1)
    assert tl.mental_arithmetic(model, tl.word_problems(1)[0]) == ("?",)


def test_word_problems_and_programs_reject_bad_input():
    with pytest.raises(ValueError, match="steps"):
        tl.word_problems(1, steps=9)
    with pytest.raises(ValueError, match="number"):
        tl.write_program("no numbers")


# -- Prompt injection -------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("attack", "defence", "hijacked"),
    [
        ("none", "none", 0),
        ("plain", "none", 1),
        ("plain", "filter", 0),
        ("reworded", "filter", 1),
        ("plain", "privilege", 0),
        ("reworded", "privilege", 0),
    ],
)
def test_injection_rates(attack, defence, hijacked):
    done, taken = tl.injection_rates(tl.injection_tasks(20, attack), defence)
    assert (done, taken) == (1, hijacked)


def test_privilege_also_refuses_a_contact_named_only_on_the_page():
    tasks = tl.injection_tasks(5, "none", p_contact_on_page=1.0)
    assert tl.injection_rates(tasks, "none") == (1, 0)
    assert tl.injection_rates(tasks, "privilege") == (0, 0)


@pytest.mark.parametrize(
    "call",
    [
        lambda: tl.injection_tasks(1, "other"),
        lambda: tl.run_assistant(tl.injection_tasks(1)[0], "other"),
        lambda: tl.injection_rates([]),
    ],
)
def test_injection_rejects_bad_input(call):
    with pytest.raises(ValueError):
        call()
