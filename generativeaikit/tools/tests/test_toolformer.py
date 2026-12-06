import numpy as np
import pytest

from generativeaikit import neural
from generativeaikit.tools import (
    TOOL_CHARS,
    ToolCallFilter,
    addition_lines,
    augment,
    call_weights,
    encode_lines,
    filter_calls,
    generate_with_tool,
    insert_call,
    strip_calls,
    tool_tokenizer,
    toolformer_base,
    with_random_calls,
)


def test_lines_calls_and_stripping_round_trip():
    lines = addition_lines(50, digits=3, seed=2)
    for s in lines:
        a, rest = s.split("+")
        b, c = rest.rstrip(".").split("=")
        assert int(a) + int(b) == int(c) and len(a) == len(b) == 3
    s = lines[0]
    for p in range(s.index("="), len(s)):
        assert strip_calls(insert_call(s, p)) == s
        assert strip_calls(insert_call(s, p, result=False)) == s
    with pytest.raises(ValueError, match="position"):
        insert_call(s, 2)
    with pytest.raises(ValueError, match="position"):
        insert_call(s, len(s))
    assert with_random_calls(lines, fraction=0.0) == lines
    mixed = with_random_calls(lines, fraction=1.0, seed=1)
    assert all("[" in m for m in mixed) and [strip_calls(m) for m in mixed] == lines


def test_encode_lines_shifts_and_pads():
    x, y = encode_lines(["12+3=15.", "1+1=2."], 10)
    tok = tool_tokenizer()
    assert tok.decode(x[0, :7]) == "12+3=15" and tok.decode(y[0, :7]) == "2+3=15."
    assert (y[1, 5:] == -1).all() and (x[1, 5:] == TOOL_CHARS.index(".")).all()
    with pytest.raises(ValueError, match="longer"):
        encode_lines(["123+456=579."], 8)


def test_call_weights():
    assert np.allclose(call_weights(3, 0.0), 1.0)
    assert np.allclose(call_weights(7, 0.25), [1, 0.75, 0.5, 0.25, 0, 0, 0])
    with pytest.raises(ValueError, match="non-negative"):
        call_weights(3, -0.1)


def _prefix_logprob(model, text, j):
    """log p(text[j] | text[:j]) from a fresh forward pass on the prefix alone."""
    ids = tool_tokenizer().encode(text[:j])[None]
    with neural.no_grad():
        logp = neural.log_softmax(model(ids)).data[0, -1]
    return logp[TOOL_CHARS.index(text[j])]


def test_filter_gain_matches_prefix_by_prefix_losses():
    model = neural.TinyGPT(len(TOOL_CHARS), 8, 1, 2, 24, seed=0)
    line = "12+34=46."
    filt = filter_calls(model, [line, "5+5=10."], tau=0.0, decay=0.5)
    assert (filt.example[:4] == 0).all() and filt.position[:4].tolist() == [5, 6, 7, 8]
    assert (filt.kept == (filt.gain >= 0.0)).all()
    p = 6
    w = call_weights(len(line) - p, 0.5)

    def loss(text, start):
        return -sum(wt * _prefix_logprob(model, text, start + t) for t, wt in enumerate(w))

    with_r, no_r = insert_call(line, p), insert_call(line, p, result=False)
    shift_r, shift_n = len(with_r) - len(line), len(no_r) - len(line)
    want = min(loss(line, p), loss(no_r, p + shift_n)) - loss(with_r, p + shift_r)
    assert abs(filt.gain[1] - want) < 1e-10


def test_augment_keeps_the_best_kept_call():
    lines = ["1+2=3.", "4+4=8.", "2+5=7."]
    filt = ToolCallFilter(
        np.array([0, 0, 1, 2]),
        np.array([3, 5, 4, 3]),
        np.array([1.0, 2.0, 5.0, 9.0]),
        np.array([True, True, True, False]),
    )
    assert augment(lines, filt) == ["1+2=3[1+2>3].", "4+4=[4+4>8]8.", "2+5=7."]


class _Scripted:
    """Emits ``script`` one character at a time, by output length."""

    def __init__(self, prompt, script):
        self.start, self.script = len(prompt), script

    def __call__(self, ids):
        logits = np.full((1, ids.shape[1], len(TOOL_CHARS)), -1.0)
        k = ids.shape[1] - self.start
        nxt = self.script[k] if k < len(self.script) else "]"
        logits[0, -1, TOOL_CHARS.index(nxt)] = 1.0
        return neural.Tensor(logits)


def test_generate_with_tool_fills_results_and_drops_errors():
    p = "17+25"
    # the tool writes "42]" over script slots 7-9; the model then writes "=42."
    model = _Scripted(p, "[17+25>" + "000" + "=42.")
    out = generate_with_tool(model, [p], use_tool=True)
    assert out == ["17+25[17+25>42]=42."]
    bare = generate_with_tool(_Scripted(p, "=43."), [p], use_tool=False)
    assert bare == ["17+25=43."]
    bad = generate_with_tool(_Scripted(p, "[+>]=1."), [p])  # malformed argument
    assert bad == ["17+25[+>]=1."]
    capped = generate_with_tool(_Scripted(p, "1111111"), [p], max_length=8)
    assert capped == ["17+25111"]
    unopened = generate_with_tool(_Scripted(p, ">=1."), [p])
    assert unopened == ["17+25>=1."]


def test_toolformer_base_checkpoint_loads_in_eval_mode():
    model = toolformer_base()
    assert not model.training and model.num_parameters() == 27008
    assert all(p.data.dtype == np.float64 for p in model.parameters())
    out = generate_with_tool(model, ["123+456"])
    assert out[0].startswith("123+456")
