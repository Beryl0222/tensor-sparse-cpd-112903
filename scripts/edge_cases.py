"""边界情形验证。"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from cpenergy import CalibrationBench, SparseCPModel, parse_bundle  # noqa: E402

BASE = {
    "axes": [2, 2, 2],
    "rank_ids": ["r"],
    "physical": {"P": [1.0], "Q": [0.5]},
    "views": [["P", "Q"], ["P", "Q"], ["P", "Q"]],
    "sources": [
        {"id": "s", "columns": ["r"], "users": [0, 1, 2],
         "multipliers": [1.0]},
    ],
    "observations": [
        {"id": "m0", "at": [0, 0, 0], "value": 1.0, "weight": 1.0},
        {"id": "m1", "at": [1, 1, 1], "value": 0.125, "weight": 1.0},
    ],
    "slices": [
        {"id": "all", "select": [[0, 1], [0, 1], [0, 1]],
         "truth": 3.0, "atol": 1.0},
    ],
    "revisions": [{"id": "r0", "factor_version": "v0"}],
    "update": {"min_scale": 0.01, "max_norm": 1.0,
               "workspace_cells": 128, "large_axes": [10, 10, 10],
               "step_atol": 1e-4},
    "directions": [],
}

# 1) 零增量方向：范数恒满足，切片值恒定。
raw = dict(BASE)
raw["directions"] = [
    {"id": "zero", "factors": "v0", "observation": "r0",
     "interval": [0.01, 0.9], "delta": []},
]
bench = CalibrationBench(parse_bundle(raw))
decision = bench.search("zero")
print("zero-delta:", decision.status, decision.delivered)
assert decision.status == "feasible"
assert abs(decision.delivered - 0.9) < 1e-12
model = bench.build_model("v0", "r0")
assert model.feasible({}, 0.5, max_norm=1.0, slices=bench.bundle.slices)

# 2) 预算极小：扫描阶段即耗尽 -> undecided，且 usable 为假。
raw2 = dict(BASE)
raw2["directions"] = [
    {"id": "d", "factors": "v0", "observation": "r0",
     "interval": [0.01, 0.9], "delta": [["P", "r", 0.8]]},
]
bench2 = CalibrationBench(parse_bundle(raw2))
dec2 = bench2.search("d", eval_budget=1)
print("budget-1:", dec2.status, dec2.usable, dec2.undecided_intervals)
assert dec2.status == "undecided"
assert dec2.usable is False
assert dec2.undecided_intervals

# 3) 范数截断在区间左侧：直接 infeasible，不做多余评估。
raw3 = dict(BASE)
raw3["update"] = dict(BASE["update"], max_norm=0.001)
raw3["directions"] = [
    {"id": "tight", "factors": "v0", "observation": "r0",
     "interval": [0.5, 0.9], "delta": [["P", "r", 1.0]]},
]
bench3 = CalibrationBench(parse_bundle(raw3))
dec3 = bench3.search("tight")
print("norm-cut:", dec3.status, dec3.norm_cut, dec3.note)
assert dec3.status == "infeasible"
assert dec3.evaluations == 0

# 4) 切片和覆盖全部登记坐标，不局限观测点。
slc = bench3.bundle.slices[0]
full = model.slice_value(slc)
manual = sum(
    model.reconstruct_at([[i, j, k]])[0]
    for i in range(2) for j in range(2) for k in range(2)
)
print("slice all-coords:", full, manual)
assert abs(full - manual) < 1e-12

# 5) 同物理行在一项乘积中多次出现：单元素切片伴随有限差分。
single = next(s for s in bench.bundle.slices if s.id == "all")
sg = model.slice_physical_gradient(single)
eps = 1e-7
for name in model.physical:
    for j in range(1):
        up = {k: v.copy() for k, v in model.physical.items()}
        dn = {k: v.copy() for k, v in model.physical.items()}
        up[name][j] += eps
        dn[name][j] -= eps
        fd = (
            SparseCPModel(bench.bundle, up).slice_value(single)
            - SparseCPModel(bench.bundle, dn).slice_value(single)
        ) / (2 * eps)
        assert abs(fd - sg[name][j]) < 1e-6, (name, fd, sg[name][j])
print("边界情形全部通过")
