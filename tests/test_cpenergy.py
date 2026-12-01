import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from cpenergy import (
    CalibrationBench,
    Workspace,
    WorkspaceExceeded,
    load_bundle,
    parse_bundle,
    slice_polynomial,
)
from cpenergy.model import SparseCPModel

BUNDLE_PATH = str(Path(__file__).resolve().parents[1] / "inputs" / "exchange.json")


class _Base(unittest.TestCase):
    def setUp(self):
        self.bundle = load_bundle(BUNDLE_PATH)
        self.bench = CalibrationBench(self.bundle)


class ReconstructionTests(_Base):
    def test_reconstruction_and_loss_contract(self):
        model = self.bench.build_model("cp-base", "r0")
        recon = model.reconstruct()
        # 交换包上的登记重建值（独立推导）。
        expected = np.asarray([0.45, 4.035, 0.5125, -0.10625])
        np.testing.assert_allclose(recon, expected, rtol=0, atol=1e-12)
        # 零是真实测量：m0 照常产生残差，不被当作缺测剔除。
        self.assertEqual(self.bundle.observations[0].value, 0.0)
        self.assertGreater(abs(model.residuals()[0]), 0.0)
        residual = recon - np.asarray([0.0, 1.25, 0.5, -0.1])
        weights = np.asarray([1.0, 0.8, 0.5, 0.75])
        self.assertAlmostEqual(
            model.loss(),
            float(0.5 * np.sum(weights * residual * residual)),
            places=12,
        )

    def test_column_order_and_source_multipliers(self):
        # equipment 来源局部列次序为 [peak, base]，倍率 [2, 0.5]。
        model = self.bench.build_model("cp-base", "r0")
        src = self.bundle.axis_source(1)
        self.assertEqual(src.columns, ("peak", "base"))
        self.assertEqual(src.multipliers, (2.0, 0.5))
        # 轴1局部行 0 绑定 Q3：逻辑因子应为倍率后的物理值。
        np.testing.assert_allclose(
            model.factors[1][0],
            [2.0 * model.physical["Q3"][1], 0.5 * model.physical["Q3"][0]],
            rtol=0,
            atol=1e-12,
        )

    def test_repeated_physical_row_in_product(self):
        # m0 坐标 (0,1,0)：轴0与轴1都引用 Q0，同一物理行在一项乘积中
        # 出现两次，重建与伴随都必须正确。
        model = self.bench.build_model("cp-base", "r0")
        m0 = self.bundle.observations[0]
        value = model.reconstruct([m0])[0]
        self.assertAlmostEqual(value, 0.45, places=12)
        # 有限差分直接对物理行扰动，验证两条别名路径都计入偏导。
        eps = 1e-7
        grad = model.physical_gradient()
        for col in range(2):
            up = {k: v.copy() for k, v in model.physical.items()}
            dn = {k: v.copy() for k, v in model.physical.items()}
            up["Q0"][col] += eps
            dn["Q0"][col] -= eps
            fd = (
                SparseCPModel(self.bundle, up, model.obs_values).loss()
                - SparseCPModel(self.bundle, dn, model.obs_values).loss()
            ) / (2 * eps)
            self.assertAlmostEqual(fd, grad["Q0"][col], delta=1e-6)


class AdjointTests(_Base):
    def test_physical_gradient_matches_finite_differences(self):
        model = self.bench.build_model("cp-cal", "r1")
        grad = model.physical_gradient()
        eps = 1e-7
        for name, row in model.physical.items():
            for col in range(row.shape[0]):
                up = {k: v.copy() for k, v in model.physical.items()}
                dn = {k: v.copy() for k, v in model.physical.items()}
                up[name][col] += eps
                dn[name][col] -= eps
                fd = (
                    SparseCPModel(self.bundle, up, model.obs_values).loss()
                    - SparseCPModel(self.bundle, dn, model.obs_values).loss()
                ) / (2 * eps)
                self.assertAlmostEqual(fd, grad[name][col], delta=1e-6)

    def test_slice_adjoint_matches_finite_differences(self):
        model = self.bench.build_model("cp-base", "r0")
        slc = next(s for s in self.bundle.slices if s.id == "repeat")
        grad = model.slice_physical_gradient(slc)
        eps = 1e-7
        for name, row in model.physical.items():
            for col in range(row.shape[0]):
                up = {k: v.copy() for k, v in model.physical.items()}
                dn = {k: v.copy() for k, v in model.physical.items()}
                up[name][col] += eps
                dn[name][col] -= eps
                fd = (
                    SparseCPModel(self.bundle, up).slice_value(slc)
                    - SparseCPModel(self.bundle, dn).slice_value(slc)
                ) / (2 * eps)
                self.assertAlmostEqual(fd, grad[name][col], delta=1e-6)


class SliceTests(_Base):
    def test_registered_slice_contraction(self):
        model = self.bench.build_model("cp-base", "r0")
        values = model.slice_values()
        # 切片和覆盖全部登记坐标，不局限于观测点。
        self.assertAlmostEqual(values["repeat"], 0.45, places=12)
        self.assertAlmostEqual(values["rare"], 0.82875, places=12)
        self.assertAlmostEqual(values["shift"], 1.322, places=12)

    def test_slice_polynomial_matches_direct_rebuild(self):
        model = self.bench.build_model("cp-cal", "r1")
        direction = next(d for d in self.bundle.directions if d.id == "coupled")
        delta = self.bundle.delta_vector(direction)
        for slc in self.bundle.slices:
            poly = slice_polynomial(model, delta, slc)
            for t in (0.0, 0.13, 0.57, 1.0):
                direct = model.apply_step(delta, t).slice_value(slc)
                via_poly = np.polyval(poly[::-1], t)
                self.assertAlmostEqual(direct, via_poly, delta=1e-10)


class CalibrationTests(_Base):
    def test_delta_aggregation_and_norm(self):
        direction = next(d for d in self.bundle.directions if d.id == "coupled")
        delta = self.bundle.delta_vector(direction)
        # 两个 (Q0, peak) 增量项必须相加。
        self.assertAlmostEqual(delta[("Q0", "peak")], 0.14, places=12)
        expected_norm = float(np.sqrt(0.14**2 + 0.12**2 + 0.6**2))
        self.assertAlmostEqual(
            SparseCPModel.delta_norm(delta), expected_norm, places=12
        )
        model = self.bench.build_model("cp-cal", "r1")
        self.assertAlmostEqual(
            model.delta_norm(delta), expected_norm, places=12
        )

    def test_revisit_is_infeasible(self):
        decision = self.bench.search("revisit")
        self.assertEqual(decision.status, "infeasible")
        self.assertIsNone(decision.delivered)
        self.assertFalse(decision.usable)
        self.assertEqual(decision.norm_cut, 0.6)
        # 独立网格证据：尝试区间内没有合格步长。
        direction = next(d for d in self.bundle.directions if d.id == "revisit")
        model = self.bench.build_model("cp-base", "r0")
        delta = self.bundle.delta_vector(direction)
        self.assertFalse(
            any(
                model.feasible(delta, t, max_norm=self.bundle.max_norm)
                for t in np.linspace(*direction.interval, 401)
            )
        )

    def test_coupled_max_step_within_tolerance(self):
        decision = self.bench.search("coupled")
        self.assertEqual(decision.status, "feasible")
        self.assertTrue(decision.usable)
        self.assertIsNotNone(decision.gap)
        self.assertLessEqual(decision.gap, self.bundle.step_atol)
        direction = next(d for d in self.bundle.directions if d.id == "coupled")
        model = self.bench.build_model("cp-cal", "r1")
        delta = self.bundle.delta_vector(direction)
        # 交付步长实际合格。
        self.assertTrue(
            model.feasible(
                delta,
                decision.delivered,
                max_norm=self.bundle.max_norm,
            )
        )
        # 上界之外紧邻的步长不合格，且与独立网格上界一致。
        grid = np.linspace(*direction.interval, 20001)
        grid_max = max(
            t for t in grid
            if model.feasible(delta, float(t), max_norm=self.bundle.max_norm)
        )
        self.assertAlmostEqual(decision.delivered, grid_max, delta=2e-4)
        self.assertFalse(
            model.feasible(
                delta,
                decision.upper_bound + 1e-3,
                max_norm=self.bundle.max_norm,
            )
        )

    def test_feasible_set_need_not_be_connected(self):
        """构造中间不合格、靠近两端合格的场景：搜索必须返回最右可行段。

        令切片和为开口向下的二次曲线
            S(t) = 4 - (t - 1.5)^2 = 1.75 + 3t - t^2，
        发布带 [2, 3] 横切抛物线，可行域是两段
        [0.0858, 0.5] 与 [2.5, 2.9142]，中间顶点附近不合格。
        """
        a = float(np.sqrt(1.75))
        s = 3.0 / a
        d0 = float((s + np.sqrt(s * s + 4.0)) / 2.0)
        d1 = float((s - np.sqrt(s * s + 4.0)) / 2.0)
        # 轴0与轴1各用独立物理行，以便给两轴不同的一次系数 d0、d1，
        # 轴2的 Q 不带增量；由此 S(t) = (a+d0 t)(a+d1 t) 为开口向下的
        # 抛物线，发布带横切产生两段可行域。
        raw = {
            "axes": [1, 1, 1],
            "rank_ids": ["r"],
            "physical": {"P": [a], "R": [a], "Q": [1.0]},
            "views": [["P"], ["R"], ["Q"]],
            "sources": [
                {"id": "s0", "columns": ["r"], "users": [0, 1, 2],
                 "multipliers": [1.0]},
            ],
            "observations": [
                {"id": "m0", "at": [0, 0, 0], "value": a * a, "weight": 1.0},
            ],
            "slices": [
                {"id": "box", "select": [[0], [0], [0]], "truth": 2.5,
                 "atol": 0.5},
            ],
            "revisions": [
                {"id": "r0", "factor_version": "v0"},
            ],
            "update": {
                "min_scale": 0.01,
                "max_norm": 100.0,
                "workspace_cells": 128,
                "large_axes": [1, 1, 1],
                "step_atol": 1e-4,
            },
            "directions": [
                {"id": "d0", "factors": "v0", "observation": "r0",
                 "interval": [0.01, 3.0],
                 "delta": [["P", "r", d0], ["R", "r", d1]]},
            ],
        }
        bench = CalibrationBench(parse_bundle(raw))
        model = bench.build_model("v0", "r0")
        delta = bench.bundle.delta_vector(bench.bundle.directions[0])

        # 左段可行、中间顶点附近不可行、右段再次可行、右端点不可行。
        self.assertTrue(model.feasible(delta, 0.3, max_norm=100.0,
                                       slices=bench.bundle.slices))
        self.assertFalse(model.feasible(delta, 1.5, max_norm=100.0,
                                        slices=bench.bundle.slices))
        self.assertTrue(model.feasible(delta, 2.7, max_norm=100.0,
                                       slices=bench.bundle.slices))
        self.assertFalse(model.feasible(delta, 3.0, max_norm=100.0,
                                        slices=bench.bundle.slices))
        decision = bench.search("d0")
        self.assertEqual(decision.status, "feasible")
        # 必须越过中间不可行带，交付右段上界 ≈ 2.9142。
        self.assertGreater(decision.delivered, 2.5)
        self.assertLess(decision.delivered, 2.92)
        self.assertTrue(
            model.feasible(delta, decision.delivered, max_norm=100.0,
                           slices=bench.bundle.slices)
        )
        self.assertLessEqual(decision.gap, 1e-4)

    def test_shared_factor_repeated_in_product_step(self):
        # revisit 方向只改 Q0/base，而 Q0 在 m0 的一项乘积中被轴0、轴1
        # 同时引用：一次步长必须经别名同时作用到两处，切片多项式必须与
        # 逐步 apply_step 的直接重建一致（含两次别名路径）。
        model = self.bench.build_model("cp-base", "r0")
        direction = next(d for d in self.bundle.directions if d.id == "revisit")
        delta = self.bundle.delta_vector(direction)
        slc = next(s for s in self.bundle.slices if s.id == "repeat")
        poly = slice_polynomial(model, delta, slc)
        for t in np.linspace(0.01, 0.6, 7):
            direct = model.apply_step(delta, float(t)).slice_value(slc)
            self.assertAlmostEqual(direct, np.polyval(poly[::-1], t),
                                   delta=1e-10)
        # 范数只按物理坐标计一次，不按别名出现次数重复计。
        self.assertAlmostEqual(SparseCPModel.delta_norm(delta), 4.0, places=12)
        # 两个读口对同一物理坐标的调整项应聚合相加（coupled 的 Q0/peak）。
        coupled = next(d for d in self.bundle.directions if d.id == "coupled")
        agg = self.bundle.delta_vector(coupled)
        self.assertEqual(len(agg), 3)
        self.assertAlmostEqual(agg[("Q0", "peak")], 0.14, places=12)

    def test_undecided_interval_when_budget_exhausted(self):
        # 评估预算小到扫描阶段就耗尽：必须返回未判定区间，优化端不可使用，
        # 且不得把已观测到的可行断点误当作可交付的最大步长。
        decision = self.bench.search("coupled", eval_budget=1)
        self.assertEqual(decision.status, "undecided")
        self.assertFalse(decision.usable)
        self.assertTrue(decision.undecided_intervals)
        # 预算充足时同一方向应能交付，证明差异确实来自证据不足。
        full = self.bench.search("coupled", eval_budget=4096)
        self.assertEqual(full.status, "feasible")
        self.assertTrue(full.usable)


class VersionTests(_Base):
    def test_revision_replaces_only_listed_values(self):
        base = self.bench.build_model("cp-base", "r0")
        cal = self.bench.build_model("cp-cal", "r1")
        # r1 只替换 Q0 的 base 列；peak 列保持。
        self.assertNotEqual(cal.physical["Q0"][0], base.physical["Q0"][0])
        self.assertEqual(cal.physical["Q0"][1], base.physical["Q0"][1])
        # 未列出的物理行完全不变。
        np.testing.assert_array_equal(
            cal.physical["Q3"], base.physical["Q3"]
        )
        # 观测只更正 m0，其余不变。
        self.assertEqual(cal.obs_values["m0"], 0.8)
        self.assertEqual(cal.obs_values["m1"], 1.25)

    def test_basis_is_retained_and_replayable(self):
        basis = self.bench.basis("cp-cal", "r1")
        self.assertEqual(basis.factor_version, "cp-cal")
        self.assertEqual(basis.observation_version, "r1")
        self.assertIn("r1", basis.source_revision_ids)
        # 快照是独立副本，外部修改不污染登记。
        basis.physical["Q0"][0] = 999.0
        again = self.bench.basis("cp-cal", "r1")
        self.assertEqual(again.physical["Q0"][0], 0.9)

    def test_direction_must_be_reconfirmed_after_version_change(self):
        direction = next(d for d in self.bundle.directions if d.id == "revisit")
        stale, reason = self.bench.direction_stale(
            direction, factor_version="cp-cal", observation_version="r1"
        )
        self.assertTrue(stale)
        self.assertIn("cp-base", reason)
        # 在新观测/因子版本上重新确认，结论带重确认说明，且不沿用旧判定。
        decision = self.bench.confirm_direction(
            direction, factor_version="cp-cal", observation_version="r1"
        )
        self.assertIn("重新确认", decision.note)
        self.assertEqual(decision.direction_id, "revisit")


class WorkspaceTests(_Base):
    def test_tiny_budget_is_rejected_not_materialized(self):
        model = self.bench.build_model("cp-base", "r0")
        model.workspace = Workspace(budget=0)
        with self.assertRaises(WorkspaceExceeded):
            model.reconstruct()
        with self.assertRaises(WorkspaceExceeded):
            model.physical_gradient()
        slc = self.bundle.slices[0]
        with self.assertRaises(WorkspaceExceeded):
            model.slice_value(slc)
        with self.assertRaises(WorkspaceExceeded):
            model.slice_physical_gradient(slc)

    def test_large_axes_stay_within_budget(self):
        raw = dict(self.bundle.raw)
        raw["axes"] = list(self.bundle.large_axes)
        raw["views"] = [
            [
                self.bundle.views[a][i % len(self.bundle.views[a])]
                for i in range(raw["axes"][a])
            ]
            for a in range(3)
        ]
        rng = np.random.default_rng(7)
        raw["observations"] = [
            {
                "id": f"m{k}",
                "at": [int(rng.integers(raw["axes"][a])) for a in range(3)],
                "value": float(rng.standard_normal()),
                "weight": 1.0,
            }
            for k in range(400)
        ]
        raw["slices"] = [
            {
                "id": slc.id,
                "select": [
                    list(range(min(raw["axes"][a], 5000))) for a in range(3)
                ],
                "truth": slc.truth,
                "atol": 1e80,
            }
            for slc in self.bundle.slices
        ]
        bundle = parse_bundle(raw)
        bench = CalibrationBench(bundle)
        model = bench.build_model("cp-base", "r0")
        self.assertEqual(model.reconstruct().shape, (400,))
        self.assertLessEqual(model.workspace.peak, bundle.workspace_cells)
        model.slice_values()
        self.assertLessEqual(model.workspace.peak, bundle.workspace_cells)
        model.physical_gradient()
        self.assertLessEqual(model.workspace.peak, bundle.workspace_cells)
        # 完整张量单元数远超预算，证明没有被物化。
        self.assertGreater(
            int(np.prod(bundle.axes)), bundle.workspace_cells * 1_000_000
        )


if __name__ == "__main__":
    unittest.main()
