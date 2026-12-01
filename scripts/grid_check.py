import sys

sys.path.insert(0, "/workspace")

import numpy as np  # noqa: E402

from cpenergy import load_bundle, CalibrationBench  # noqa: E402

b = load_bundle("/workspace/inputs/exchange.json")
bench = CalibrationBench(b)

for did, fv, ov in [("revisit", "cp-base", "r0"), ("coupled", "cp-cal", "r1")]:
    direction = next(d for d in b.directions if d.id == did)
    model = bench.build_model(fv, ov)
    delta = b.delta_vector(direction)
    lo, hi = direction.interval
    ts = np.linspace(lo, hi, 20001)
    feasible = []
    for t in ts:
        if model.feasible(delta, float(t), max_norm=b.max_norm):
            feasible.append(float(t))
    print(did, "grid feasible count:", len(feasible))
    if feasible:
        print("  min/max feasible on grid:", feasible[0], feasible[-1])
    # 逐切片诊断
    slc = next(s for s in b.slices if s.id == "repeat")
    vals = [model.apply_step(delta, float(t)).slice_value(slc) for t in ts[::2000]]
    print("  repeat S(t) samples:", [round(v, 4) for v in vals])
    print("  repeat band:", slc.truth - slc.atol, slc.truth + slc.atol)
