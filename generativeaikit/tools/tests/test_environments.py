import pytest

from generativeaikit.tools import (
    Calculator,
    GridWorld,
    KeyValueStore,
    SQLTable,
    ToolBox,
    parse_action,
    random_company,
)


@pytest.mark.parametrize(
    ("expr", "want"),
    [
        ("1 + 2 * 3", "7"),
        ("(1 + 2) * 3", "9"),
        ("10 - 4 - 3", "3"),
        ("8 / 4 / 2", "1"),
        ("-(2 + 3)", "-5"),
        ("1.5 * 2", "3"),
        ("1 / 3", "0.333333"),
        ("2 $ 3", "error: bad character '$'"),
        ("(1 + 2", "error: unexpected end"),
        ("(1 + 2 3)", "error: expected ')'"),
        ("1 2", "error: unexpected '2'"),
        ("* 2", "error: unexpected '*'"),
        ("4 / (2 - 2)", "error: division by zero"),
    ],
)
def test_calculator_matches_python_arithmetic(expr, want):
    assert Calculator()(expr) == want


def test_key_value_store_and_table():
    kv = KeyValueStore()
    assert kv("a=1") == "stored a" and kv(" a ") == "1" and kv("A") == "not found: A"
    t = SQLTable(("name", "team"), [("Ann", "x"), ("Bo", "x"), ("Cy", "y")])
    assert t("select name where team = x") == "Ann, Bo"
    assert t("SELECT name WHERE dept = x") == "error: no column dept"
    assert t("DELETE name").startswith("error: expected SELECT")


def test_gridworld_walls_border_and_reset():
    g = GridWorld(2, frozenset(), (0, 0), (1, 1))
    assert g("up") == "blocked at (0, 0)" and g("left") == "blocked at (0, 0)"
    assert g("down") == "at (1, 0)" and g("right") == "goal at (1, 1)"
    assert g("fly") == "error: unknown move fly"
    assert g.reset() == (0, 0) and g.position == (0, 0)


def test_toolbox_counts_calls_and_parses_brackets():
    box = ToolBox({"Echo": lambda s: s})
    assert parse_action(" Echo[a [b] c] ") == ("Echo", "a [b] c")
    assert box("Echo[x]") == "x" and box("Echo x") == "error: invalid action"
    assert box("Other[x]") == "error: unknown tool Other"
    assert box.calls == 3


def test_random_company_tools_answer_from_the_tree():
    c = random_company(8, seed=3)
    assert len(set(c.names)) == 8 and c.names[0] not in c.manager
    for name in c.names[1:]:  # every chain reaches the CEO
        seen = name
        for _ in range(8):
            seen = c.manager.get(seen, seen)
        assert seen == c.names[0]
    who = c.names[1]
    box = c.tools(missing=frozenset({c.names[2]}))
    assert box(f"Manager[{who}]") == c.manager[who]
    assert box(f"Salary[SELECT salary WHERE name = {who}]") == str(c.salary[who])
    assert box(f"Salary[SELECT salary WHERE name = {c.names[2]}]") == "no rows"
    with pytest.raises(ValueError, match="at most"):
        random_company(30)
