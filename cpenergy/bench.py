"""校准台：版本登记、修订回查、方向重新确认与分块重建门面。

* 因子版本与观测版本均按 ``revisions`` 登记；版本更正只替换明确列出的
  观测值或物理行，其余沿用基线。
* 方向记录了选择它时所用的因子/观测版本；任一版本被更换后，旧方向必须
  重新确认（即使旧模型上切片曾经达标）。
* 校准台保留每个版本的构建依据（快照），可回查旧版本。
* 支持为另一批轴和记录重新申请重建、伴随与可用步长：只需用新的交换包
  构造新的 :class:`CalibrationBench`，所有计算仍按同一工作区预算分块，
  不物化完整三阶张量。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

from .calibration import StepDecision, max_feasible_step, search_direction
from .exchange import Bundle, Direction, load_bundle, parse_bundle
from .model import SparseCPModel
from .workspace import Workspace


@dataclass
class VersionBasis:
    """某个版本组合的构建依据，供回查。"""

    factor_version: str
    observation_version: str
    physical: dict[str, np.ndarray]
    obs_values: dict[str, float]
    source_revision_ids: tuple[str, ...]
    note: str = ""


class CalibrationBench:
    def __init__(self, bundle: Bundle, workspace: Workspace | None = None) -> None:
        self.bundle = bundle
        self.workspace = workspace or bundle.make_workspace()
        self._basis: dict[tuple[str, str], VersionBasis] = {}
        self._factor_chain = self._build_factor_chain()
        self._observation_chain = self._build_observation_chain()

    @classmethod
    def from_path(cls, path: str) -> "CalibrationBench":
        return cls(load_bundle(path))

    @classmethod
    def from_bundle_dict(cls, raw: Mapping[str, Any]) -> "CalibrationBench":
        return cls(parse_bundle(dict(raw)))

    # ------------------------------------------------------------------
    # 版本链
    # ------------------------------------------------------------------
    def _build_factor_chain(self) -> dict[str, tuple[str, ...]]:
        """因子版本 -> 构建它所需的有序修订 id 链。"""
        chain: dict[str, tuple[str, ...]] = {}
        seen: list[str] = []
        for rev in self.bundle.revisions:
            seen.append(rev.id)
            chain[rev.factor_version] = tuple(seen)
        return chain

    def _build_observation_chain(self) -> dict[str, tuple[str, ...]]:
        """观测版本 -> 截至该修订的有序修订 id 链。"""
        chain: dict[str, tuple[str, ...]] = {}
        seen: list[str] = []
        for rev in self.bundle.revisions:
            seen.append(rev.id)
            chain[rev.id] = tuple(seen)
        return chain

    def _materialize(
        self, factor_version: str, observation_version: str
    ) -> VersionBasis:
        key = (factor_version, observation_version)
        cached = self._basis.get(key)
        if cached is not None:
            return cached

        physical = {
            name: row.copy() for name, row in self.bundle.physical.items()
        }
        factor_revs = set(self._factor_chain[factor_version])
        for rev in self.bundle.revisions:
            if rev.id in factor_revs:
                for name, row in rev.physical.items():
                    physical[name] = row.copy()

        obs_values = {obs.id: obs.value for obs in self.bundle.observations}
        obs_revs = self._observation_chain[observation_version]
        applied_changes: list[str] = []
        for rev in self.bundle.revisions:
            if rev.id in obs_revs:
                for obs_id, value in rev.change.items():
                    obs_values[obs_id] = float(value)
                    applied_changes.append(f"{rev.id}:{obs_id}")

        basis = VersionBasis(
            factor_version=factor_version,
            observation_version=observation_version,
            physical=physical,
            obs_values=obs_values,
            source_revision_ids=tuple(
                dict.fromkeys(
                    list(self._factor_chain[factor_version]) + list(obs_revs)
                )
            ),
            note="观测更正：" + (",".join(applied_changes) if applied_changes else "无"),
        )
        self._basis[key] = basis
        return basis

    def build_model(
        self, factor_version: str, observation_version: str
    ) -> SparseCPModel:
        """按登记版本构建模型（旧版本依据可回查）。"""
        if factor_version not in self._factor_chain:
            raise KeyError(f"未登记的因子版本 {factor_version}")
        if observation_version not in self._observation_chain:
            raise KeyError(f"未登记的观测版本 {observation_version}")
        basis = self._materialize(factor_version, observation_version)
        return SparseCPModel(
            self.bundle,
            basis.physical,
            basis.obs_values,
            workspace=self.workspace,
        )

    def basis(self, factor_version: str, observation_version: str) -> VersionBasis:
        """返回版本组合的构建依据快照（独立副本）。"""
        basis = self._materialize(factor_version, observation_version)
        return VersionBasis(
            factor_version=basis.factor_version,
            observation_version=basis.observation_version,
            physical={k: v.copy() for k, v in basis.physical.items()},
            obs_values=dict(basis.obs_values),
            source_revision_ids=basis.source_revision_ids,
            note=basis.note,
        )

    def versions(self) -> list[tuple[str, str]]:
        return list(self._basis.keys())

    # ------------------------------------------------------------------
    # 方向重新确认
    # ------------------------------------------------------------------
    def direction_stale(
        self,
        direction: Direction,
        factor_version: str | None = None,
        observation_version: str | None = None,
    ) -> tuple[bool, str]:
        """方向所用版本与当前给定版本不一致时即失效，需要重新确认。"""
        factor_version = factor_version or direction.factors
        observation_version = observation_version or direction.observation
        reasons = []
        if factor_version != direction.factors:
            reasons.append(
                f"因子版本 {direction.factors} -> {factor_version}"
            )
        if observation_version != direction.observation:
            reasons.append(
                f"观测版本 {direction.observation} -> {observation_version}"
            )
        return (bool(reasons), "；".join(reasons))

    def confirm_direction(
        self,
        direction: Direction,
        *,
        factor_version: str | None = None,
        observation_version: str | None = None,
        eval_budget: int = 4096,
    ) -> StepDecision:
        """在（可能已更新的）版本上重新确认并搜索最大可行步长。"""
        factor_version = factor_version or direction.factors
        observation_version = observation_version or direction.observation
        stale, reason = self.direction_stale(
            direction, factor_version, observation_version
        )
        model = self.build_model(factor_version, observation_version)
        delta = self.bundle.delta_vector(direction)
        decision = max_feasible_step(
            model,
            delta,
            direction.interval,
            max_norm=self.bundle.max_norm,
            step_atol=self.bundle.step_atol,
            eval_budget=eval_budget,
        )
        decision.direction_id = direction.id
        if stale:
            decision.note = (
                f"旧方向已按新版本重新确认（{reason}）。" + decision.note
            )
        return decision

    # ------------------------------------------------------------------
    # 门面：重建 / 损失 / 伴随 / 切片 / 步长
    # ------------------------------------------------------------------
    def reconstruct(
        self, factor_version: str, observation_version: str
    ) -> np.ndarray:
        return self.build_model(factor_version, observation_version).reconstruct()

    def loss(self, factor_version: str, observation_version: str) -> float:
        return self.build_model(factor_version, observation_version).loss()

    def physical_gradient(
        self, factor_version: str, observation_version: str
    ) -> dict[str, np.ndarray]:
        return self.build_model(
            factor_version, observation_version
        ).physical_gradient()

    def slice_values(
        self, factor_version: str, observation_version: str
    ) -> dict[str, float]:
        return self.build_model(
            factor_version, observation_version
        ).slice_values()

    def slice_value(
        self, factor_version: str, observation_version: str, slice_id: str
    ) -> float:
        model = self.build_model(factor_version, observation_version)
        slc = next(s for s in self.bundle.slices if s.id == slice_id)
        return model.slice_value(slc)

    def search(
        self, direction_id: str, *, eval_budget: int = 4096
    ) -> StepDecision:
        direction = next(
            d for d in self.bundle.directions if d.id == direction_id
        )
        model = self.build_model(direction.factors, direction.observation)
        return search_direction(model, direction, eval_budget=eval_budget)

    def contracted_coords(
        self,
        factor_version: str,
        observation_version: str,
        coords: np.ndarray,
    ) -> np.ndarray:
        """为另一批坐标重新申请重建（分块，不物化完整张量）。"""
        model = self.build_model(factor_version, observation_version)
        return model.reconstruct_at(coords)
