"""交换包解析与静态校验。

解析严格遵循 ``交换格式.md``：

* ``physical`` 的列按 ``rank_ids`` 解释；
* 各轴局部行通过 ``views`` 绑定到物理行；
* 来源 ``sources`` 声明局部列次序（可能与 ``rank_ids`` 不同）、使用该来源
  的轴（``users``）以及每个局部列的逻辑倍率；
* 物理伴随必须乘回对应来源倍率，见 :mod:`cpenergy.model`；
* 观测按身份登记逻辑坐标，零是真实测量值，缺测点不进损失（交换包中未登记
  即缺失）；
* 切片的 ``select`` 是每轴可选索引集合，真值是该盒体内全部登记坐标的
  重建和（不局限于观测点）。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .workspace import Workspace


@dataclass(frozen=True)
class Observation:
    id: str
    at: tuple[int, int, int]
    value: float
    weight: float


@dataclass(frozen=True)
class Slice:
    id: str
    select: tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]
    truth: float
    atol: float


@dataclass(frozen=True)
class Source:
    id: str
    columns: tuple[str, ...]
    users: tuple[int, ...]
    multipliers: tuple[float, ...]


@dataclass(frozen=True)
class Revision:
    id: str
    factor_version: str
    change: dict[str, float]
    physical: dict[str, np.ndarray]


@dataclass(frozen=True)
class Direction:
    id: str
    factors: str
    observation: str
    interval: tuple[float, float]
    delta: tuple[tuple[str, str, float], ...]


@dataclass
class Bundle:
    """解析后的交换包（保留原始字典以便回查）。"""

    raw: dict[str, Any]
    axes: tuple[int, int, int]
    rank_ids: tuple[str, ...]
    physical: dict[str, np.ndarray]
    views: tuple[tuple[str, ...], ...]
    sources: tuple[Source, ...]
    observations: tuple[Observation, ...]
    slices: tuple[Slice, ...]
    revisions: tuple[Revision, ...]
    directions: tuple[Direction, ...]
    min_scale: float
    max_norm: float
    workspace_cells: int
    large_axes: tuple[int, int, int]
    step_atol: float

    # ---- 便捷查询 -----------------------------------------------------
    def axis_source(self, axis: int) -> Source:
        """返回绑定到指定轴的唯一来源。"""
        for src in self.sources:
            if axis in src.users:
                return src
        raise KeyError(f"轴 {axis} 没有声明来源")

    def delta_vector(self, direction: Direction) -> dict[tuple[str, str], float]:
        """把方向的物理增量项按相同（物理行, 物理列）聚合相加。"""
        out: dict[tuple[str, str], float] = {}
        for row, column, value in direction.delta:
            if row not in self.physical:
                raise KeyError(f"方向 {direction.id} 引用了未知物理行 {row}")
            if column not in self.rank_ids:
                raise KeyError(f"方向 {direction.id} 引用了未知列 {column}")
            key = (row, column)
            out[key] = out.get(key, 0.0) + float(value)
        return out

    def make_workspace(self) -> Workspace:
        return Workspace(self.workspace_cells)


def load_bundle(path: str | Path) -> Bundle:
    """从磁盘读取交换包。"""
    with open(path, "r", encoding="utf-8") as fh:
        return parse_bundle(json.load(fh))


def parse_bundle(raw: dict[str, Any]) -> Bundle:
    """解析并静态校验交换包字典。"""
    axes = tuple(int(v) for v in raw["axes"])
    if len(axes) != 3:
        raise ValueError("axes 必须给出三个轴的长度")
    rank_ids = tuple(raw["rank_ids"])
    n_rank = len(rank_ids)
    rank_index = {name: i for i, name in enumerate(rank_ids)}

    physical: dict[str, np.ndarray] = {}
    for name, row in raw["physical"].items():
        arr = np.asarray(row, dtype=np.float64)
        if arr.shape != (n_rank,):
            raise ValueError(f"物理行 {name} 的长度与秩数不一致")
        physical[name] = arr.copy()

    views = tuple(tuple(v) for v in raw["views"])
    if len(views) != 3:
        raise ValueError("views 必须对应三个轴")
    for axis, (names, length) in enumerate(zip(views, axes)):
        if len(names) != length:
            raise ValueError(f"轴 {axis} 的 view 长度与 axes 不符")
        for name in names:
            if name not in physical:
                raise KeyError(f"view 引用了未登记的物理行 {name}")

    sources: list[Source] = []
    covered_axes: set[int] = set()
    for item in raw["sources"]:
        cols = tuple(item["columns"])
        users = tuple(int(u) for u in item["users"])
        mults = tuple(float(m) for m in item["multipliers"])
        if len(cols) != n_rank or len(mults) != n_rank:
            raise ValueError(f"来源 {item['id']} 的列/倍率数量与秩数不一致")
        if any(c not in rank_index for c in cols):
            raise ValueError(f"来源 {item['id']} 声明了未知列")
        if len(set(users)) != len(users) or any(u not in range(3) for u in users):
            raise ValueError(f"来源 {item['id']} 的 users 非法")
        overlap = covered_axes.intersection(users)
        if overlap:
            raise ValueError(f"轴 {overlap} 被多个来源重复声明")
        covered_axes.update(users)
        sources.append(Source(item["id"], cols, users, mults))
    if covered_axes != {0, 1, 2}:
        raise ValueError("三个轴都必须恰好被一个来源覆盖")

    observations = tuple(
        Observation(
            id=str(item["id"]),
            at=tuple(int(v) for v in item["at"]),
            value=float(item["value"]),
            weight=float(item["weight"]),
        )
        for item in raw["observations"]
    )
    seen_ids: set[str] = set()
    for obs in observations:
        if obs.id in seen_ids:
            raise ValueError(f"观测 id 重复：{obs.id}")
        seen_ids.add(obs.id)
        if len(obs.at) != 3 or any(
            not (0 <= idx < axes[a]) for a, idx in enumerate(obs.at)
        ):
            raise ValueError(f"观测 {obs.id} 的坐标越界")
        if obs.weight < 0:
            raise ValueError(f"观测 {obs.id} 的权重不可为负")

    slices = tuple(
        Slice(
            id=str(item["id"]),
            select=tuple(tuple(int(v) for v in choices) for choices in item["select"]),
            truth=float(item["truth"]),
            atol=float(item["atol"]),
        )
        for item in raw["slices"]
    )
    for slc in slices:
        if len(slc.select) != 3:
            raise ValueError(f"切片 {slc.id} 必须给出三轴选择")
        for axis, choices in enumerate(slc.select):
            if len(choices) == 0 or any(
                not (0 <= idx < axes[axis]) for idx in choices
            ):
                raise ValueError(f"切片 {slc.id} 的轴 {axis} 选择非法")
            if len(set(choices)) != len(choices):
                raise ValueError(f"切片 {slc.id} 的轴 {axis} 存在重复索引")
        if slc.atol < 0:
            raise ValueError(f"切片 {slc.id} 的 atol 不可为负")

    revisions = tuple(
        Revision(
            id=str(item["id"]),
            factor_version=str(item["factor_version"]),
            change=dict(item.get("change", {})),
            physical={
                name: np.asarray(row, dtype=np.float64).copy()
                for name, row in item.get("physical", {}).items()
            },
        )
        for item in raw["revisions"]
    )
    rev_ids = {rev.id for rev in revisions}
    for rev in revisions:
        for name in rev.physical:
            if name not in physical:
                raise KeyError(f"修订 {rev.id} 替换了未知物理行 {name}")
            if rev.physical[name].shape != (n_rank,):
                raise ValueError(f"修订 {rev.id} 的物理行 {name} 形状不符")
        for obs_id in rev.change:
            if obs_id not in seen_ids:
                raise KeyError(f"修订 {rev.id} 更正了未知观测 {obs_id}")

    directions = tuple(
        Direction(
            id=str(item["id"]),
            factors=str(item["factors"]),
            observation=str(item["observation"]),
            interval=(float(item["interval"][0]), float(item["interval"][1])),
            delta=tuple(
                (str(row), str(col), float(value)) for row, col, value in item["delta"]
            ),
        )
        for item in raw["directions"]
    )
    dir_factors = {d.factors for d in directions}
    factor_versions = {rev.factor_version for rev in revisions}
    unknown_factors = dir_factors - factor_versions
    if unknown_factors:
        raise ValueError(f"方向引用了未登记的因子版本：{sorted(unknown_factors)}")
    for d in directions:
        if d.observation not in rev_ids:
            raise ValueError(f"方向 {d.id} 引用了未登记的观测版本 {d.observation}")
        if not d.interval[0] <= d.interval[1]:
            raise ValueError(f"方向 {d.id} 的区间非法")

    update = raw["update"]
    return Bundle(
        raw=raw,
        axes=axes,
        rank_ids=rank_ids,
        physical=physical,
        views=views,
        sources=tuple(sources),
        observations=observations,
        slices=slices,
        revisions=revisions,
        directions=directions,
        min_scale=float(update["min_scale"]),
        max_norm=float(update["max_norm"]),
        workspace_cells=int(update["workspace_cells"]),
        large_axes=tuple(int(v) for v in update["large_axes"]),
        step_atol=float(update["step_atol"]),
    )
