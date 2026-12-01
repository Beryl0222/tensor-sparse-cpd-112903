"""随机化交叉验证：以密集完整张量为参照核对全部内核。"""

import sys
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from cpenergy import (  # noqa: E402
    CalibrationBench,
    SparseCPModel,
    Workspace,
    parse_bundle,
)
from cpenergy.calibration import max_feasible_step, slice_polynomial  # noqa: E402

rng = np.random.default_rng(20261201)


def make_bundle(axes, n_rank, n_phys, n_obs, n_slices, seed):
    r = np.random.default_rng(seed)
    rank_ids = [f"r{k}" for k in range(n_rank)]
    phys_names = [f"P{k}" for k in range(n_phys)]
    physical = {n: r.normal(size=n_rank) for n in phys_names}
    views = [
        [phys_names[r.integers(n_phys)] for _ in range(axes[a])]
        for a in range(3)
    ]
    # 三个来源，列次序随机打乱，倍率随机。
    sources = []
    for a in range(3):
        perm = list(r.permutation(n_rank))
        sources.append({
            "id": f"src{a}",
            "columns": [rank_ids[j] for j in perm],
            "users": [a],
            "multipliers": list(r.uniform(0.5, 2.0, size=n_rank)),
        })
    obs = []
    used = set()
    for k in range(n_obs):
        while True:
            at = tuple(int(r.integers(axes[a])) for a in range(3))
            if at not in used:
                used.add(at)
                break
        obs.append({"id": f"m{k}", "at": list(at),
                    "value": float(r.normal()), "weight": float(r.uniform(0.1, 2))})
    slices = []
    for k in range(n_slices):
        select = [
            sorted(set(r.integers(axes[a], size=min(axes[a], 2 + k)).tolist()))
            for a in range(3)
        ]
        slices.append({"id": f"s{k}", "select": select,
                       "truth": float(r.normal() * 3),
                       "atol": float(r.uniform(0.2, 2.0))})
    return {
        "axes": list(axes), "rank_ids": rank_ids, "physical": physical,
        "views": views, "sources": sources, "observations": obs,
        "slices": slices,
        "revisions": [{"id": "r0", "factor_version": "v0"}],
        "update": {"min_scale": 0.01, "max_norm": 2.0,
                   "workspace_cells": 64, "large_axes": [100, 100, 100],
                   "step_atol": 1e-3},
        "directions": [{
            "id": "d0", "factors": "v0", "observation": "r0",
            "interval": [0.02, 1.2],
            "delta": [
                [phys_names[int(r.integers(n_phys))],
                 rank_ids[int(r.integers(n_rank))],
                 float(r.normal() * 0.4)]
                for _ in range(5)
            ],
        }],
    }


def dense_tensor(model):
    axes = model.bundle.axes
    out = np.zeros(axes)
    for coord in product(*(range(a) for a in axes)):
        out[coord] = model.reconstruct_at([coord])[0]
    return out


def dense_gradient(model, eps=1e-7):
    grad = {n: np.zeros_like(row) for n, row in model.physical.items()}
    for name, row in model.physical.items():
        for j in range(row.shape[0]):
            up = {k: v.copy() for k, v in model.physical.items()}
            dn = {k: v.copy() for k, v in model.physical.items()}
            up[name][j] += eps
            dn[name][j] -= eps
            grad[name][j] = (
                SparseCPModel(model.bundle, up, model.obs_values).loss()
                - SparseCPModel(model.bundle, dn, model.obs_values).loss()
            ) / (2 * eps)
    return grad


for seed in range(40):
    raw = make_bundle((5, 4, 4), 2, 6, 12, 2, seed)
    bundle = parse_bundle(raw)
    bench = CalibrationBench(bundle, workspace=Workspace(budget=64))
    model = bench.build_model("v0", "r0")

    # 1) 重建对照密集张量。
    dense = dense_tensor(model)
    coords = [o.at for o in bundle.observations]
    ref = np.asarray([dense[c] for c in coords])
    np.testing.assert_allclose(model.reconstruct(), ref, atol=1e-11)

    # 2) 损失对照。
    w = np.asarray([o.weight for o in bundle.observations])
    y = np.asarray([o.value for o in bundle.observations])
    ref_loss = 0.5 * np.sum(w * (ref - y) ** 2)
    assert abs(model.loss() - ref_loss) < 1e-11

    # 3) 物理伴随对照有限差分。
    grad = model.physical_gradient()
    fd = dense_gradient(model)
    for name in grad:
        np.testing.assert_allclose(grad[name], fd[name], atol=2e-6)

    # 4) 切片对照密集张量求和。
    for slc in bundle.slices:
        sel = np.ix_(*[np.asarray(c) for c in slc.select])
        ref_slice = float(dense[sel].sum())
        assert abs(model.slice_value(slc) - ref_slice) < 1e-10
        # 切片多项式对照逐步直接重建。
        direction = bundle.directions[0]
        delta = bundle.delta_vector(direction)
        poly = slice_polynomial(model, delta, slc)
        for t in (0.0, 0.3, 0.7, 1.2):
            direct = model.apply_step(delta, t).slice_value(slc)
            assert abs(np.polyval(poly[::-1], t) - direct) < 1e-10

    # 5) 工作区峰值不超预算，且从未物化完整张量（axes 乘积 > 预算）。
    assert model.workspace.peak <= 64
    assert int(np.prod(bundle.axes)) > 64

    # 6) 步长搜索对照 4001 点网格。
    direction = bundle.directions[0]
    decision = max_feasible_step(
        model, delta, direction.interval,
        max_norm=bundle.max_norm, step_atol=bundle.step_atol,
        eval_budget=2048,
    )
    grid = np.linspace(*direction.interval, 4001)
    grid_ok = [float(t) for t in grid
               if model.feasible(delta, float(t), max_norm=bundle.max_norm)]
    if decision.status == "feasible":
        assert grid_ok, seed
        assert decision.delivered >= max(grid_ok) - 2e-3, (seed, decision.delivered, max(grid_ok))
        assert model.feasible(delta, decision.delivered,
                              max_norm=bundle.max_norm)
        assert decision.gap <= bundle.step_atol + 1e-12
    elif decision.status == "infeasible":
        assert not grid_ok, seed

print("40 个随机包全部通过：重建/损失/伴随/切片/多项式/工作区/步长搜索一致")
