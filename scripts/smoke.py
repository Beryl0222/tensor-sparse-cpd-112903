import sys

sys.path.insert(0, "/workspace")

import numpy as np  # noqa: E402

from cpenergy import load_bundle, CalibrationBench  # noqa: E402

b = load_bundle("/workspace/inputs/exchange.json")
bench = CalibrationBench(b)
m = bench.build_model("cp-base", "r0")
print("recon:", m.reconstruct())
print("resid:", m.residuals())
print("loss:", m.loss())
print("slices:", m.slice_values())
g = m.physical_gradient()
for k in sorted(g):
    print("grad", k, g[k])
print("Q0 base grad (expect ~1.0):", g["Q0"][0])
print("workspace peak:", m.workspace.peak, "budget:", b.workspace_cells)

dec = bench.search("revisit")
print(dec)

dec2 = bench.search("coupled")
print(dec2)
