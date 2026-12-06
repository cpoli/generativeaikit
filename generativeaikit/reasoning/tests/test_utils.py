"""Bundled checkpoints are rebuilt with the architecture they were trained with."""

import numpy as np
import pytest

from generativeaikit.reasoning import utils


def test_build_model_kinds_and_unknown_slug():
    assert utils.build_model("mixed").config.context == 64
    assert utils.build_model("icl").dim == 4
    assert utils.build_model("coconut").backbone.context == 40
    assert utils.build_model("verifier_process").lm.config.context == 48
    with pytest.raises(ValueError, match="unknown model"):
        utils.build_model("gpt4")


@pytest.mark.parametrize("slug", sorted(utils.MODELS))
def test_every_checkpoint_loads(slug):
    model = utils.load_model(slug)
    fresh = utils.build_model(slug)
    assert model.state_dict().keys() == fresh.state_dict().keys()
    assert all(v.dtype == np.float64 for v in model.state_dict().values())
