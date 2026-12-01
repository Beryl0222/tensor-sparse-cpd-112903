"""校准步长搜索。

所有约束都是步长 ``t`` 的低阶函数：

* 物理增量二范数：``t * ||delta|| <= max_norm``，给出线性截断；
* 每个登记切片的重建和：每个物理行在步长下是线性函数，三轴收缩后是
  次数不超过 3 的多项式 ``S(t)``，发布范围要求
  ``truth - atol <= S(t) <= truth + atol``。

因此可行集是若干闭区间的并，区间端点只能出现在约束多项式的实根处，
中间步长不合格而两端合格的情形天然可处理。搜索流程：

1. 求全部约束多项式在尝试区间内的实根，与端点合并为断点；
2. 用当前模型做数值可行性判定（直接证据，而非仅信多项式符号）；
3. 对最靠右的可行段二分，使交付步长与真实上界的差不超过 ``step_atol``；
4. 评估预算耗尽仍无法分清时，返回仍未判定的候选区间，优化端不可使用。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Mapping, Sequence

import numpy as np

from .exchange import Direction, Slice
from .model import Cell, SparseCPModel
from .workspace import WorkspaceExceeded

POLY_DEGREE = 3
_FEASIBLE = "feasible"
_INFEASIBLE = "infeasible"
_UNDECIDED = "undecided"


@dataclass
class StepDecision:
    """步长搜索结论。"""

    direction_id: str
    status: str  # feasible | infeasible | undecided
    interval: tuple[float, float]
    delivered: float | None = None
    upper_bound: float | None = None
    gap: float | None = None
    norm_cut: float | None = None
    evaluations: int = 0
    feasible_samples: list[float] = field(default_factory=list)
    undecided_intervals: list[tuple[float, float]] = field(default_factory=list)
    note: str = ""

    @property
    def usable(self) -> bool:
        """优化端只有拿到带保证的可行步长才可使用。"""
        return self.status == _FEASIBLE and self.delivered is not None


# ----------------------------------------------------------------------
# 多项式构造
# ----------------------------------------------------------------------
def _row_step_poly(
    model: SparseCPModel, delta: Mapping[Cell, float]
) -> dict[str, np.ndarray]:
    """每个物理行在步长 t 下的系数，形状 (R, 2)：[常数项, 一次项]。"""
    polys: dict[str, np.ndarray] = {}
    for name, row in model.physical.items():
        coef = np.zeros((row.shape[0], 2), dtype=np.float64)
        coef[:, 0] = row
        for col_idx, col_name in enumerate(model.rank_ids):
            value = delta.get((name, col_name))
            if value is not None:
                coef[col_idx, 1] = float(value)
        polys[name] = coef
    return polys


def _axis_sum_poly(
    model: SparseCPModel,
    row_polys: Mapping[str, np.ndarray],
    axis: int,
    choices: Sequence[int],
) -> np.ndarray:
    """轴因子和关于 t 的逐秩线性多项式，形状 (R, 2)，分块累加。"""
    src = model.bundle.axis_source(axis)
    view = model.bundle.views[axis]
    rank = len(model.rank_ids)
    total = np.zeros((rank, 2), dtype=np.float64)
    width = model.workspace.chunk_width(2 * rank + 1)
    choices_arr = np.asarray(choices, dtype=np.int64)
    for start in range(0, len(choices_arr), width):
        stop = min(len(choices_arr), start + width)
        b = stop - start
        with model.workspace.cells(b, label=f"poly-index-a{axis}"):
            idx = choices_arr[start:stop].copy()
        with model.workspace.cells(b * 2 * rank, label=f"poly-sum-a{axis}"):
            block = np.zeros((b, rank, 2), dtype=np.float64)
            for local_col, col_name in enumerate(src.columns):
                phys_col = model.rank_index[col_name]
                mult = src.multipliers[local_col]
                for k, local_row in enumerate(idx):
                    phys_row = view[local_row]
                    block[k, local_col, :] = (
                        mult * row_polys[phys_row][phys_col, :]
                    )
            total += block.sum(axis=0)
    return total


def slice_polynomial(
    model: SparseCPModel, delta: Mapping[Cell, float], slc: Slice
) -> np.ndarray:
    """切片收缩和 S(t) 的系数，按次数从低到高，长度至多 4。"""
    row_polys = _row_step_poly(model, delta)
    axis_polys = [
        _axis_sum_poly(model, row_polys, axis, choices)
        for axis, choices in enumerate(slc.select)
    ]
    rank = len(model.rank_ids)
    poly = np.zeros(POLY_DEGREE + 1, dtype=np.float64)
    for r in range(rank):
        l0, l1, l2 = (axis_polys[a][r, :] for a in range(3))
        # (l00 + l01 t)(l10 + l11 t)(l20 + l21 t)
        c0 = l0[0] * l1[0] * l2[0]
        c1 = (
            l0[1] * l1[0] * l2[0]
            + l0[0] * l1[1] * l2[0]
            + l0[0] * l1[0] * l2[1]
        )
        c2 = (
            l0[1] * l1[1] * l2[0]
            + l0[1] * l1[0] * l2[1]
            + l0[0] * l1[1] * l2[1]
        )
        c3 = l0[1] * l1[1] * l2[1]
        poly += np.asarray([c0, c1, c2, c3], dtype=np.float64)
    return poly


# ----------------------------------------------------------------------
# 实根与断点
# ----------------------------------------------------------------------
def _real_roots(poly: np.ndarray, lo: float, hi: float) -> list[float]:
    """多项式在闭区间 [lo, hi] 内的去重实根。"""
    coef = np.trim_zeros(np.asarray(poly, dtype=np.float64), trim="b")
    if coef.size <= 1:
        return []
    if coef.size == 2:  # 一次
        root = -coef[0] / coef[1]
        return [root] if lo - 1e-15 <= root <= hi + 1e-15 else []
    roots = np.roots(coef)
    real = [float(r.real) for r in roots if abs(r.imag) <= 1e-12]
    picked = [r for r in real if lo - 1e-12 <= r <= hi + 1e-12]
    picked = [min(hi, max(lo, r)) for r in picked]
    picked.sort()
    merged: list[float] = []
    for root in picked:
        if not merged or abs(root - merged[-1]) > 1e-10:
            merged.append(root)
    return merged


def _evaluate_poly(poly: np.ndarray, t: float) -> float:
    return float(np.polyval(poly[::-1], t))


# ----------------------------------------------------------------------
# 主搜索
# ----------------------------------------------------------------------
def max_feasible_step(
    model: SparseCPModel,
    delta: Mapping[Cell, float],
    interval: tuple[float, float],
    *,
    max_norm: float,
    step_atol: float,
    slices: Sequence[Slice] | None = None,
    eval_budget: int = 4096,
    fallback_cells: int = 256,
) -> StepDecision:
    """寻找区间内足以交付的最大可行步长。

    返回 :class:`StepDecision`；``status == "feasible"`` 时 ``delivered``
    已经过模型直接判定为合格，且与真实最大可行值的差距不超过
    ``step_atol``。预算不足或数值上无法分清时给出未判定区间。
    """
    if slices is None:
        slices = model.bundle.slices
    lo, hi = float(interval[0]), float(interval[1])
    if not lo <= hi:
        raise ValueError("尝试区间非法")
    decision = StepDecision(
        direction_id="", status="", interval=(lo, hi), norm_cut=None
    )

    norm = model.delta_norm(delta)
    notes: list[str] = []
    if norm > 0.0:
        norm_cut = max_norm / norm
        decision.norm_cut = norm_cut
        if norm_cut < lo - 1e-12:
            decision.status = _INFEASIBLE
            decision.note = (
                f"物理增量截断 t<={norm_cut:.6g} 位于尝试区间左侧"
            )
            return decision
        search_hi = min(hi, norm_cut)
    else:
        search_hi = hi
    search_lo = lo

    # ---- 约束多项式与断点 -------------------------------------------
    constraints: list[np.ndarray] = []
    for slc in slices:
        poly = slice_polynomial(model, delta, slc)
        constraints.append(poly - _constant_poly(slc.truth + slc.atol))
        constraints.append(_constant_poly(slc.truth - slc.atol) - poly)

    breaks = {search_lo, search_hi}
    for poly in constraints:
        for root in _real_roots(poly, search_lo, search_hi):
            breaks.add(root)
    breakpoints = sorted(breaks)

    evaluations = 0

    def check(t: float) -> str:
        nonlocal evaluations
        if evaluations >= eval_budget:
            return _UNDECIDED
        try:
            ok = model.feasible(delta, t, max_norm=max_norm, slices=slices)
        except WorkspaceExceeded:
            raise
        evaluations += 1
        return _FEASIBLE if ok else _INFEASIBLE

    # ---- 扫描断点与相邻开区间 ---------------------------------------
    # point_marks：每个断点的直接可行性标记；
    # interval_marks：相邻断点之间开区间（以中点为证据）的标记。
    point_marks: list[tuple[float, str]] = []
    interval_marks: list[tuple[float, float, str]] = []
    for i, point in enumerate(breakpoints):
        point_marks.append((point, check(point)))
        if i + 1 < len(breakpoints):
            nxt = breakpoints[i + 1]
            interval_marks.append((point, nxt, check(0.5 * (point + nxt))))

    ran_out = any(mark == _UNDECIDED for _, mark in point_marks) or any(
        mark == _UNDECIDED for _, _, mark in interval_marks
    )
    undecided: list[tuple[float, float]] = []
    for i, (a, b, mark) in enumerate(interval_marks):
        if mark == _UNDECIDED or point_marks[i][1] == _UNDECIDED:
            undecided.append((a, b))
    if point_marks[-1][1] == _UNDECIDED:
        undecided.append((breakpoints[-1], breakpoints[-1]))

    feasible_points = [t for t, mark in point_marks if mark == _FEASIBLE]
    for a, b, mark in interval_marks:
        if mark == _FEASIBLE:
            feasible_points.append(0.5 * (a + b))
    decision.feasible_samples = sorted(set(feasible_points))

    # ---- 定位最靠右的可行开区间 -------------------------------------
    target_lo: float | None = None
    target_hi: float | None = None
    for a, b, mid_mark in reversed(interval_marks):
        if mid_mark == _FEASIBLE:
            target_lo, target_hi = a, b
            break
    if target_lo is None:
        # 扫描阶段预算耗尽时，任何"不可行/孤立可行"结论都证据不足，
        # 必须按未判定处理，优化端不可使用。
        if ran_out:
            decision.status = _UNDECIDED
            decision.undecided_intervals = _merge_intervals(undecided)
            decision.evaluations = evaluations
            decision.note = "评估预算在扫描阶段耗尽，无法排除未判定区间"
            return decision
        # 预算充足仍无可行开区间：检查断点（整段退化或只在端点合格）。
        right_feasible = [t for t, mark in point_marks if mark == _FEASIBLE]
        if right_feasible:
            t = max(right_feasible)
            decision.status = _FEASIBLE
            decision.delivered = t
            decision.upper_bound = t
            decision.gap = 0.0
            decision.evaluations = evaluations
            decision.note = "；".join(notes) or "最大可行点为孤立断点"
            return decision
        decision.evaluations = evaluations
        decision.status = _INFEASIBLE
        decision.note = "全部断点与区间均不合格"
        return decision

    # 右断点的可行性决定真实上界位置。
    right_status = next(mark for t, mark in point_marks if t == target_hi)
    left_status = next(mark for t, mark in point_marks if t == target_lo)

    # 即使找到了可行开区间，若它右侧还有扫描阶段未判定的区间，就无法
    # 证明当前步长是"最大可行值"，整体只能按未判定交付给优化端。
    right_side_unknown = [
        (a, b) for a, b in undecided if b > target_hi + 1e-12
    ]
    if right_side_unknown:
        decision.status = _UNDECIDED
        decision.undecided_intervals = _merge_intervals(
            undecided + [(target_lo, target_hi)]
        )
        decision.evaluations = evaluations
        decision.note = "可行段右侧仍有未判定区间，无法证明最大可行步长"
        return decision

    if right_status == _FEASIBLE:
        # 可行段一直延伸到右断点，交付右端点（已直接验证）。
        decision.status = _FEASIBLE
        decision.delivered = target_hi
        decision.upper_bound = target_hi
        decision.gap = 0.0
        decision.evaluations = evaluations
        decision.note = "；".join(notes) or "右端点经直接判定合格"
        return decision

    if right_status == _UNDECIDED:
        decision.status = _UNDECIDED
        decision.undecided_intervals = _merge_intervals(
            undecided + [(target_lo, target_hi)]
        )
        decision.evaluations = evaluations
        decision.note = "右断点可行性未判定，预算不足"
        return decision

    # 右端点不合格：真实上界在 (target_lo, target_hi) 内，用二分夹逼。
    low = target_lo if left_status == _FEASIBLE else _first_feasible(
        model, delta, target_lo, target_hi, max_norm, slices
    )
    if low is None:
        # 理论上不应发生（中点可行）；保守转未判定。
        decision.status = _UNDECIDED
        decision.undecided_intervals = _merge_intervals(
            undecided + [(target_lo, target_hi)]
        )
        decision.evaluations = evaluations
        decision.note = "可行段端点数值异常，无法夹逼"
        return decision

    high = target_hi
    while high - low > step_atol:
        if evaluations >= eval_budget:
            decision.status = _UNDECIDED
            decision.undecided_intervals = _merge_intervals(
                undecided + [(low, high)]
            )
            decision.evaluations = evaluations
            decision.note = (
                f"二分预算不足，剩余未判定宽度 {high - low:.3g} "
                f"> step_atol={step_atol:g}"
            )
            return decision
        mid = 0.5 * (low + high)
        mid_status = check(mid)
        if mid_status == _UNDECIDED:
            decision.status = _UNDECIDED
            decision.undecided_intervals = _merge_intervals(
                undecided + [(low, high)]
            )
            decision.evaluations = evaluations
            decision.note = "二分中点可行性未判定，预算不足"
            return decision
        if mid_status == _FEASIBLE:
            low = mid
        else:
            high = mid

    # 交付前用当前模型再做一次直接判定，确保证据真实合格。
    final_check = check(low)
    decision.evaluations = evaluations
    if final_check != _FEASIBLE:
        decision.status = _UNDECIDED
        decision.undecided_intervals = _merge_intervals(
            undecided + [(low, high)]
        )
        decision.note = "交付点复核未通过，转为未判定"
        return decision
    decision.status = _FEASIBLE
    decision.delivered = low
    decision.upper_bound = high
    decision.gap = high - low
    decision.note = "；".join(notes) or "二分夹逼至约定误差内"
    return decision


def search_direction(
    model: SparseCPModel,
    direction: Direction,
    *,
    eval_budget: int = 4096,
) -> StepDecision:
    """按交换包方向条目直接搜索。"""
    delta = model.bundle.delta_vector(direction)
    decision = max_feasible_step(
        model,
        delta,
        direction.interval,
        max_norm=model.bundle.max_norm,
        step_atol=model.bundle.step_atol,
        eval_budget=eval_budget,
    )
    decision.direction_id = direction.id
    return decision


# ----------------------------------------------------------------------
# 辅助
# ----------------------------------------------------------------------
def _constant_poly(value: float) -> np.ndarray:
    return np.asarray([float(value), 0.0, 0.0, 0.0], dtype=np.float64)


def _merge_intervals(
    intervals: Sequence[tuple[float, float]],
) -> list[tuple[float, float]]:
    if not intervals:
        return []
    ordered = sorted((a, b) for a, b in intervals)
    merged = [list(ordered[0])]
    for a, b in ordered[1:]:
        if a <= merged[-1][1] + 1e-12:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return [(a, b) for a, b in merged]


def _first_feasible(
    model: SparseCPModel,
    delta: Mapping[Cell, float],
    lo: float,
    hi: float,
    max_norm: float,
    slices: Sequence[Slice],
) -> float | None:
    """左端点数值上不合格时，向内找一个可行点。"""
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if math.isclose(mid, lo, rel_tol=0.0, abs_tol=1e-14):
            return None
        if model.feasible(delta, mid, max_norm=max_norm, slices=slices):
            return mid
        lo = mid
    return None
