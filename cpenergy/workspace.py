"""工作区记账与分块。

交换协议规定：工作区按 *活跃的额外张量和索引单元* 计数。因子矩阵、物理行
以及作为结果返回的梯度属于模型本体，不计入工作区；计算过程中临时申请的
张量（如一批观测的逐秩乘积）与索引数组按同时存活的单元数计入。

任何内核在申请前都经过 :class:`Workspace` 校验，因此预算给定时不可能
物化完整三阶张量：单元数超预算会直接抛出 :class:`WorkspaceExceeded`。
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field


class WorkspaceExceeded(RuntimeError):
    """申请的临时单元会使活跃工作区超出预算。"""


@dataclass
class Workspace:
    """活跃临时单元的记账器。

    Parameters
    ----------
    budget:
        允许同时存活的最大单元数；``None`` 表示不限制（仅用于测试与小规模
        离线计算）。
    """

    budget: int | None = None
    active: int = field(default=0, init=False)
    peak: int = field(default=0, init=False)
    events: list[str] = field(default_factory=list, init=False)

    @contextmanager
    def cells(self, n: int, label: str = "tmp"):
        """登记 ``n`` 个临时单元的存活区间。"""
        n = int(n)
        if n < 0:
            raise ValueError("临时单元数不可为负")
        if self.budget is not None and self.active + n > self.budget:
            raise WorkspaceExceeded(
                f"工作区超预算：需要再申请 {n} 个单元（{label}），"
                f"当前活跃 {self.active}，预算 {self.budget}"
            )
        self.active += n
        self.peak = max(self.peak, self.active)
        self.events.append(f"+{n}:{label}:active={self.active}")
        try:
            yield n
        finally:
            self.active -= n
            self.events.append(f"-{n}:{label}:active={self.active}")

    def chunk_width(self, width_per_item: int) -> int:
        """按每项占用的单元数给出不超过预算的最大分块宽度。"""
        width_per_item = max(1, int(width_per_item))
        if self.budget is None:
            return 1 << 30
        return max(1, self.budget // width_per_item)
