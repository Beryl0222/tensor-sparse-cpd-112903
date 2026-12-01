import sys

sys.path.insert(0, "/workspace")

import numpy as np  # noqa: E402

from cpenergy import load_bundle, CalibrationBench, Workspace, WorkspaceExceeded  # noqa: E402
from cpenergy.calibration import slice_polynomial  # noqa: E402

b = load_bundle("/workspace/inputs/exchange.json")
bench = CalibrationBench(b)
m = bench.build_model("cp-base", "r0")

# ---- 1. 物理梯度有限差分（含别名、同物理行多次出现） ----
g = m.physical_gradient()
eps = 1e-7
max_err = 0.0
for name in m.physical:
    for j in range(2):
        row_up = {k: v.copy() for k, v in m.physical.items()}
        row_dn = {k: v.copy() for k, v in m.physical.items()}
        row_up[name][j] += eps
        row_dn[name][j] -= eps
        lu = SparseCPModelLoss = None
        from cpenergy import SparseCPModel
        lu = SparseCPModel(b, row_up, m.obs_values).loss()
        ld = SparseCPModel(b, row_dn, m.obs_values).loss()
        fd = (lu - ld) / (2 * eps)
        err = abs(fd - g[name][j])
        max_err = max(max_err, err)
        print(f"grad {name}[{j}] analytic={g[name][j]:.8f} fd={fd:.8f} err={err:.2e}")
assert max_err < 1e-6, max_err

# ---- 2. 切片伴随有限差分（repeat 含 Q0 两次别名） ----
slc = next(s for s in b.slices if s.id == "repeat")
sg = m.slice_physical_gradient(slc)
max_err = 0.0
for name in m.physical:
    for j in range(2):
        row_up = {k: v.copy() for k, v in m.physical.items()}
        row_dn = {k: v.copy() for k, v in m.physical.items()}
        row_up[name][j] += eps
        row_dn[name][j] -= eps
        from cpenergy import SparseCPModel
        vu = SparseCPModel(b, row_up, m.obs_values).slice_value(slc)
        vd = SparseCPModel(b, row_dn, m.obs_values).slice_value(slc)
        fd = (vu - vd) / (2 * eps)
        err = abs(fd - sg[name][j])
        max_err = max(max_err, err)
print("slice grad max err:", max_err)
assert max_err < 1e-6

# ---- 3. 切片多项式与直接重建一致 ----
direction = b.directions[0]
delta = b.delta_vector(direction)
poly = slice_polynomial(m, delta, slc)
for t in (0.0, 0.01, 0.3, 0.6):
    via_poly = np.polyval(poly[::-1], t)
    direct = m.apply_step(delta, t).slice_value(slc)
    print(f"poly t={t}: {via_poly:.10f} direct {direct:.10f}")
    assert abs(via_poly - direct) < 1e-10

# ---- 4. 工作区硬约束：极小预算直接拒绝 ----
tiny = Workspace(budget=4)
m2 = bench.build_model("cp-base", "r0")
m2.workspace = tiny
try:
    m2.reconstruct()
    raise SystemExit("应当触发 WorkspaceExceeded")
except WorkspaceExceeded as exc:
    print("workspace guard ok:", exc)

# ---- 5. 大轴：物化完整张量会有 32771*455*401 ~ 6e9 单元 ----
large = dict(b.raw)
large["axes"] = list(b.update_axes()) if hasattr(b, "update_axes") else list(b.large_axes)
large["views"] = [
    [b.views[a][i % len(b.views[a])] for i in range(large["axes"][a])]
    for a in range(3)
]
large_obs = []
rng = np.random.default_rng(0)
for k in range(500):
    large_obs.append({
        "id": f"m{k}",
        "at": [int(rng.integers(large["axes"][a])) for a in range(3)],
        "value": float(rng.standard_normal()),
        "weight": 1.0,
    })
large["observations"] = large_obs
large_slices = []
for sid in ("rare", "shift", "repeat"):
    src = next(s for s in b.slices if s.id == sid)
    large_slices.append({
        "id": sid,
        "select": [
            list(range(min(large["axes"][a], 4000))) for a in range(3)
        ],
        "truth": src.truth,
        "atol": 1e60,  # 只验证分块计算可完成
    })
large["slices"] = large_slices

from cpenergy import parse_bundle
lb = parse_bundle(large)
lbench = CalibrationBench(lb)
lm = lbench.build_model("cp-base", "r0")
rec = lm.reconstruct()
print("large recon shape:", rec.shape, "workspace peak:", lm.workspace.peak,
      "budget:", lb.workspace_cells)
assert lm.workspace.peak <= lb.workspace_cells
vals = lm.slice_values()
print("large slices ok:", {k: round(v, 3) for k, v in vals.items()})
assert lm.workspace.peak <= lb.workspace_cells
g_large = lm.physical_gradient()
print("large gradient rows:", len(g_large), "peak:", lm.workspace.peak)
assert lm.workspace.peak <= lb.workspace_cells
print("ALL CHECKS PASSED")
