import numpy as np
import pytest

from generativeaikit.tools import (
    CompanyQuestion,
    GridWorld,
    MemoryStream,
    ParametricMemory,
    ToolBox,
    act_only,
    chain_of_thought,
    company_questions,
    debate,
    random_company,
    random_maze,
    react,
    react_then_cot,
    reflexion,
    village,
)


@pytest.fixture(scope="module")
def company():
    return random_company(10, seed=4)


def _question(company, i=1, lower=False):
    x = company.names[i]
    total = company.salary[x] + company.salary[company.manager[x]]
    subject = x.lower() if lower else x
    return CompanyQuestion(f"q {subject}", subject, str(total))


def test_questions_have_true_answers(company):
    for q in company_questions(company, 30, lowercase=0.5, seed=1):
        x = q.subject.title()
        assert q.answer == str(company.salary[x] + company.salary[company.manager[x]])
    lowered = [q.subject.islower() for q in company_questions(company, 400, 0.5, seed=2)]
    assert abs(np.mean(lowered) - 0.5) < 0.08


def test_react_recovers_case_errors_and_act_only_loops(company):
    q = _question(company, lower=True)
    t = react(q, company.tools())
    assert t.success and [s.action.split("[")[0] for s in t.steps] == [
        "Manager", "Manager", "Salary", "Salary", "Calculator", "Finish",
    ]  # fmt: skip
    assert "capitalised" in t.transcript()
    a = act_only(q, company.tools(), max_steps=5)
    assert a.answer is None and not a.success and len(a.steps) == 5
    assert act_only(_question(company), company.tools()).success


def test_missing_facts_stop_tools_and_cot_backoff_uses_memory(company):
    q = _question(company)
    tools = company.tools(missing=frozenset({company.manager[company.names[1]]}))
    t = react(q, tools)
    assert t.answer is None and t.steps[-1].action == "Finish[unknown]"
    assert act_only(q, tools).answer is None
    assert react_then_cot(q, tools, ParametricMemory(company, p_know=1.0)).success
    assert not react_then_cot(q, tools, ParametricMemory(company, p_know=0.0)).success
    direct = react_then_cot(q, company.tools(), ParametricMemory(company, p_know=0.0))
    assert direct.success and direct.steps[-1].action == f"Finish[{q.answer}]"


def test_react_unknown_person_and_step_budget(company):
    q = CompanyQuestion("q", "nobody", "0")
    assert react(q, company.tools()).steps[-1].thought.endswith("company records.")
    assert react(_question(company), company.tools(), max_steps=3).answer is None


def test_parametric_memory_hallucinates_at_rate(company):
    m = ParametricMemory(company, p_know=0.0, seed=1)
    assert all(m.manager(x) != b for x, b in company.manager.items())
    assert all(m.salary(x) != s for x, s in company.salary.items())
    assert m.manager("Nobody") == company.names[0] and m.salary("Nobody") == 0
    m = ParametricMemory(company, 0.6, seed=5)
    for q in company_questions(company, 50, seed=3):
        x = q.subject.title()
        b = company.manager[x]
        knows = m.manager(x) == b and m.salary(x) == company.salary[x]
        knows = knows and m.salary(b) == company.salary[b]
        assert chain_of_thought(q, m).success == knows  # all three facts are needed


def test_random_maze_is_solvable_and_reflexion_helps():
    g = random_maze(4, 0.9, seed=0)  # dense walls: the generator retries until solvable
    assert g.goal == (3, 3) and g.start not in g.walls
    mazes = [random_maze(10, 0.35, seed=s) for s in range(40)]
    base = reflexion(mazes, trials=4, max_steps=35, memory=0, epsilon=0.0, seed=0)
    refl = reflexion(mazes, trials=4, max_steps=35, memory=3, epsilon=0.0, seed=0)
    assert base.success[:, 0].tolist() == refl.success[:, 0].tolist()
    assert refl.solved_by[-1] > base.solved_by[-1]
    assert np.all(np.diff(refl.solved_by) >= 0)
    failed = [r for r in refl.reflections if r]
    assert failed and failed[0][0].startswith("Trial 1 failed; dead ends at")


def test_reflexion_on_an_open_and_a_closed_grid():
    open_grid = GridWorld(3, frozenset(), (0, 0), (2, 2))
    assert reflexion([open_grid], trials=2, max_steps=10).success.all()
    boxed = GridWorld(3, frozenset({(0, 1), (1, 0), (1, 1)}), (0, 0), (2, 2))
    r = reflexion([boxed], trials=2, max_steps=10, epsilon=1.0)
    assert not r.success.any() and r.reflections[0][0] == "Trial 1 failed; dead ends at []."


def test_debate_closed_forms_and_correlation():
    r = debate(3, 400, 0, p_correct=0.5, seed=0)
    assert r.answers.shape == (1, 3, 400) and abs(r.accuracy[0] - 0.5) < 0.05
    assert debate(5, 50, 2, p_correct=0.0, verify=1.0, seed=1).accuracy.tolist() == [0, 0, 0]
    v = debate(3, 400, 1, p_correct=0.5, verify=1.0, seed=2)
    any_right = (v.answers[0] == v.truth).any(axis=0).mean()
    assert abs(v.accuracy[1] - any_right) < 1e-10  # one correct agent convinces everyone
    lo = debate(3, 400, 3, 0.5, verify=0.5, correlation=0.0, seed=3).accuracy
    hi = debate(3, 400, 3, 0.5, verify=0.5, correlation=0.9, seed=3).accuracy
    assert lo[-1] - lo[0] > hi[-1] - hi[0] > 0


def test_memory_stream_scores_and_reflection():
    s = MemoryStream(decay=0.5, reflect_threshold=10)
    assert s.retrieve("x", 0) == []
    s.add(0, "red apple", 1)
    assert np.allclose(s.scores("red apple", 0), [0.0])  # one record: nothing to normalise
    s.add(1, "blue sky", 5)
    s.add(2, "green grass", 5)
    assert len(s) == 4 and s.records[-1].kind == "reflection"
    assert s.records[-1].text == "reflection: blue sky; green grass; red apple"
    assert abs(s.records[-1].importance - 11 / 3) < 1e-10
    s.add(3, "ate soup", 9)  # pending restarts after a reflection
    assert len(s) == 5
    s.weights = (1.0, 0.0, 0.0)
    assert s.retrieve("anything", 3, k=2)[0].text == "ate soup"
    assert np.allclose(s.scores("q", 3), np.array([0, 1, 3, 3, 7]) / 7)  # 0.5 ** (3 - t)


def test_village_spreads_news_only_with_importance():
    full = village(10, 20, seed=0)
    recency = village(10, 20, weights=(1.0, 0.0, 0.0), seed=0)
    assert abs(full.aware[0] - 0.1) < 1e-10 and np.all(np.diff(full.aware) >= 0)
    assert full.aware.sum() > recency.aware.sum() and full.attended > recency.attended


def test_toolbox_type_is_used(company):
    assert isinstance(company.tools(), ToolBox)
