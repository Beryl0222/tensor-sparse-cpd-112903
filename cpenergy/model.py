"""稀疏 CP 模型：重建、损失、物理伴随与切片收缩。

模型值只在登记坐标上计算，全程按工作区分块，任何路径都不会构造完整
三阶张量（``axes`` 的乘积可以远超工作区预算）。

物理伴随规则（见交换格式）：
    局部逻辑因子 A[axis][i, j] = multiplier_j * physical[q][r]
其中 ``q = views[axis][i]``，``r`` 是来源局部列 ``j`` 所声明的物理列。
因此
    dL / d physical[q][r] = multiplier_j * dL / d A[axis][i, j]
同一物理行被多个轴/多个局部行引用（别名）时，各条贡献全部累加——包括
同一项乘积中同一物理行出现多次的情形。
"""

from __future__ import annotations

from typing import Iterable, Mapping, Sequence

import numpy as np

from .exchange import Bundle, Observation, Slice
from .workspace import Workspace

Cell = tuple[str, str]


class SparseCPModel:
    """某个因子版本与某套观测取值下的稀疏 CP 模型。"""

    def __init__(
        self,
        bundle: Bundle,
        physical: Mapping[str, np.ndarray],
        obs_values: Mapping[str, float] | None = None,
        workspace: Workspace | None = None,
    ) -> None:
        self.bundle = bundle
        self.workspace = workspace or bundle.make_workspace()
        self.rank_ids = bundle.rank_ids
        self.rank_index = {name: i for i, name in enumerate(bundle.rank_ids)}
        self._rank = len(bundle.rank_ids)

        self.physical: dict[str, np.ndarray] = {
            name: np.asarray(row, dtype=np.float64).copy()
            for name, row in physical.items()
        }
        missing = set(bundle.physical) - set(self.physical)
        if missing:
            raise KeyError(f"缺少物理行：{sorted(missing)}")

        # 观测取值可被观测版本（修订）覆盖；零值保持零，不参与的缺测点
        # 本来就没有登记。
        self.obs_values: dict[str, float] = {
            obs.id: obs.value for obs in bundle.observations
        }
        if obs_values:
            unknown = set(obs_values) - set(self.obs_values)
            if unknown:
                raise KeyError(f"修订了未登记观测：{sorted(unknown)}")
            self.obs_values.update(obs_values)

        self.factors = self._build_logical_factors()

        # 预登记的观测坐标（模型元数据，非工作区临时张量）。
        self.obs_index = np.asarray(
            [obs.at for obs in bundle.observations], dtype=np.int64
        )
        self.obs_weights = np.asarray(
            [obs.weight for obs in bundle.observations], dtype=np.float64
        )

    # ------------------------------------------------------------------
    # 构造
    # ------------------------------------------------------------------
    def _build_logical_factors(self) -> list[np.ndarray]:
        factors: list[np.ndarray] = []
        for axis, length in enumerate(self.bundle.axes):
            src = self.bundle.axis_source(axis)
            mat = np.zeros((length, self._rank), dtype=np.float64)
            view = self.bundle.views[axis]
            for local_col, col_name in enumerate(src.columns):
                phys_col = self.rank_index[col_name]
                mult = src.multipliers[local_col]
                for local_row, phys_row in enumerate(view):
                    mat[local_row, local_col] = (
                        mult * self.physical[phys_row][phys_col]
                    )
            factors.append(mat)
        return factors

    def copy_with(
        self,
        physical_updates: Mapping[str, np.ndarray] | None = None,
        obs_values: Mapping[str, float] | None = None,
    ) -> "SparseCPModel":
        """以替换若干物理行/观测取值的方式派生新版本。"""
        merged = {name: row.copy() for name, row in self.physical.items()}
        if physical_updates:
            for name, row in physical_updates.items():
                if name not in merged:
                    raise KeyError(f"未知物理行 {name}")
                merged[name] = np.asarray(row, dtype=np.float64).copy()
        merged_obs = dict(self.obs_values)
        if obs_values:
            merged_obs.update(obs_values)
        return SparseCPModel(
            self.bundle, merged, merged_obs, workspace=self.workspace
        )

    def apply_step(
        self, delta: Mapping[Cell, float], step: float
    ) -> "SparseCPModel":
        """把聚合后的物理增量按 ``step`` 作用到所有别名，返回新模型。"""
        updated = {name: row.copy() for name, row in self.physical.items()}
        for (row, col), value in delta.items():
            updated[row][self.rank_index[col]] += step * float(value)
        return SparseCPModel(
            self.bundle, updated, self.obs_values, workspace=self.workspace
        )

    # ------------------------------------------------------------------
    # 稀疏重建
    # ------------------------------------------------------------------
    def reconstruct(
        self, observations: Sequence[Observation] | None = None
    ) -> np.ndarray:
        """登记观测坐标上的 CP 重建值，分块计算。"""
        if observations is None:
            observations = self.bundle.observations
        coords = np.asarray(
            [obs.at for obs in observations], dtype=np.int64
        ).reshape(len(observations), 3)
        return self._reconstruct_coords(coords, "recon")

    def reconstruct_at(self, coords: Iterable[Sequence[int]]) -> np.ndarray:
        """对任意逻辑坐标集合求重建值（仍然分块、不物化张量）。"""
        coords = np.asarray(list(coords), dtype=np.int64)
        if coords.ndim != 2 or coords.shape[1] != 3:
            raise ValueError("坐标必须是 (n, 3) 的逻辑索引")
        return self._reconstruct_coords(coords, "at")

    def _reconstruct_coords(
        self, coords: np.ndarray, label: str
    ) -> np.ndarray:
        n = coords.shape[0]
        r = self._rank
        width = self.workspace.chunk_width(7 * r + 4)
        out = np.empty(n, dtype=np.float64)
        for start in range(0, n, width):
            stop = min(n, start + width)
            b = stop - start
            with self.workspace.cells(3 * b, label=f"{label}-index"):
                idx = coords[start:stop].copy()
            with self.workspace.cells(4 * b * r + b, label=f"{label}-tmp"):
                prod = (
                    self.factors[0][idx[:, 0]]
                    * self.factors[1][idx[:, 1]]
                    * self.factors[2][idx[:, 2]]
                )
                out[start:stop] = prod.sum(axis=1)
        return out

    # ------------------------------------------------------------------
    # 损失
    # ------------------------------------------------------------------
    def residuals(self) -> np.ndarray:
        """重建减测量；测得零值照常产生残差。"""
        rebuilt = self.reconstruct()
        measured = np.asarray(
            [self.obs_values[obs.id] for obs in self.bundle.observations],
            dtype=np.float64,
        )
        return rebuilt - measured

    def loss(self) -> float:
        """权重乘半平方残差之和。"""
        residual = self.residuals()
        return float(0.5 * np.sum(self.obs_weights * residual * residual))

    # ------------------------------------------------------------------
    # 物理伴随
    # ------------------------------------------------------------------
    def physical_gradient(self) -> dict[str, np.ndarray]:
        """损失对每个物理行的梯度，别名贡献全部累加。"""
        n_obs = len(self.bundle.observations)
        r = self._rank
        logical_grad = [
            np.zeros_like(mat) for mat in self.factors
        ]  # 模型本体，不计工作区
        coords = self.obs_index
        residual = self.residuals()
        width = self.workspace.chunk_width(6 * r + 3)
        for start in range(0, n_obs, width):
            stop = min(n_obs, start + width)
            b = stop - start
            with self.workspace.cells(4 * b, label="grad-index"):
                idx = coords[start:stop].copy()
                wr = (
                    self.obs_weights[start:stop] * residual[start:stop]
                ).copy()  # (b,)
            with self.workspace.cells(6 * b * r, label="grad-tmp"):
                a0 = self.factors[0][idx[:, 0]]
                a1 = self.factors[1][idx[:, 1]]
                a2 = self.factors[2][idx[:, 2]]
                g0 = (wr[:, None] * a1 * a2)
                g1 = (wr[:, None] * a0 * a2)
                g2 = (wr[:, None] * a0 * a1)
            np.add.at(logical_grad[0], idx[:, 0], g0)
            np.add.at(logical_grad[1], idx[:, 1], g1)
            np.add.at(logical_grad[2], idx[:, 2], g2)
        return self._logical_to_physical(logical_grad)

    def _logical_to_physical(
        self, logical_grad: Sequence[np.ndarray]
    ) -> dict[str, np.ndarray]:
        """把局部逻辑伴随按来源倍率映射回物理行，别名累加。"""
        grad = {
            name: np.zeros_like(row) for name, row in self.physical.items()
        }
        for axis, g_axis in enumerate(logical_grad):
            src = self.bundle.axis_source(axis)
            view = self.bundle.views[axis]
            for local_col, col_name in enumerate(src.columns):
                phys_col = self.rank_index[col_name]
                mult = src.multipliers[local_col]
                for local_row, phys_row in enumerate(view):
                    grad[phys_row][phys_col] += mult * g_axis[local_row, local_col]
        return grad

    # ------------------------------------------------------------------
    # 登记切片：真实收缩和
    # ------------------------------------------------------------------
    def _axis_sum(self, choices: Sequence[int], axis: int) -> np.ndarray:
        """某轴在给定局部行集合上的逐秩因子和，分块计算。"""
        r = self._rank
        width = self.workspace.chunk_width(r + 1)
        total = np.zeros(r, dtype=np.float64)
        choices_arr = np.asarray(choices, dtype=np.int64)
        for start in range(0, len(choices_arr), width):
            stop = min(len(choices_arr), start + width)
            b = stop - start
            with self.workspace.cells(b, label=f"slice-index-a{axis}"):
                idx = choices_arr[start:stop].copy()
            with self.workspace.cells(b * r, label=f"slice-sum-a{axis}"):
                block = self.factors[axis][idx]
                total += block.sum(axis=0)
        return total

    def slice_value(self, slc: Slice | str) -> float:
        """切片盒体内全部登记坐标的重建和（不局限于观测点）。"""
        if isinstance(slc, str):
            slc = next(s for s in self.bundle.slices if s.id == slc)
        sums = [
            self._axis_sum(choices, axis)
            for axis, choices in enumerate(slc.select)
        ]
        return float(np.sum(sums[0] * sums[1] * sums[2]))

    def slice_values(self) -> dict[str, float]:
        return {slc.id: self.slice_value(slc) for slc in self.bundle.slices}

    def slice_physical_gradient(self, slc: Slice | str) -> dict[str, np.ndarray]:
        """切片收缩和对物理行的伴随（供校验与测试）。"""
        if isinstance(slc, str):
            slc = next(s for s in self.bundle.slices if s.id == slc)
        sums = [
            self._axis_sum(choices, axis)
            for axis, choices in enumerate(slc.select)
        ]
        r = self._rank
        logical_grad = [np.zeros_like(mat) for mat in self.factors]
        for axis, choices in enumerate(slc.select):
            other = [a for a in range(3) if a != axis]
            profile = sums[other[0]] * sums[other[1]]  # (R,)
            for i in choices:
                logical_grad[axis][i, :] += profile
        return self._logical_to_physical(logical_grad)

    # ------------------------------------------------------------------
    # 物理增量与步长
    # ------------------------------------------------------------------
    @staticmethod
    def delta_norm(delta: Mapping[Cell, float]) -> float:
        """聚合后物理增量的二范数。"""
        return float(np.sqrt(sum(float(v) * float(v) for v in delta.values())))

    def feasible(
        self,
        delta: Mapping[Cell, float],
        step: float,
        max_norm: float | None = None,
        slices: Sequence[Slice] | None = None,
        norm_tol: float = 1e-10,
        atol_eps: float = 1e-10,
    ) -> bool:
        """直接按当前数值证据判定候选步长是否合格。"""
        if max_norm is not None:
            norm = self.delta_norm(delta) * abs(float(step))
            if norm > max_norm + norm_tol * max(1.0, abs(max_norm)):
                return False
        candidate = self.apply_step(delta, step)
        if slices is None:
            slices = self.bundle.slices
        for slc in slices:
            value = candidate.slice_value(slc)
            if abs(value - slc.truth) > slc.atol + atol_eps:
                return False
        return True
