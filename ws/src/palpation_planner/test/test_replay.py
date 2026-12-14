# 実機なしのテスト: 統合（ROS 化する前）が保存した plan.json のプロファイルを入れて、同じ構えが出るか
#   cd /ws/src/palpation_planner && python3 -m pytest test -q
import glob
import json
import os

import numpy as np
import pytest

from palpation_planner.core import Planner

HERE = os.path.dirname(__file__)
POLICY = os.path.join(HERE, "..", "models", "run11.zip")


def nan(xs):
    return [np.nan if v is None else v for v in xs]


@pytest.mark.parametrize("path", sorted(glob.glob(os.path.join(HERE, "data", "plan_*.json"))))
def test_same_as_before(path):
    d = json.load(open(path, encoding="utf-8"))
    old = d["plan"]
    g = Planner({2: POLICY, 1: None}).plan(nan(d["precise"]["profile_u"]), nan(d["precise"]["profile_v"]), old["use_rl"])
    assert g.fingers == old["fingers"]
    assert g.R == pytest.approx(old["R"], abs=1e-6) and g.r == pytest.approx(old["r"], abs=1e-6)
    assert np.allclose(g.act, old["act"], atol=1e-4)
    for k in ("slide", "slide_pad", "roll", "forward", "lateral", "height"):
        assert getattr(g, k) == pytest.approx(old["placement"][k], abs=1e-4), k
