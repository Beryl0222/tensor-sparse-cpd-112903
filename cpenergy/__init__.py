"""能耗预测层：稀疏 CP 重建、物理伴随与校准步长搜索。"""

from .bench import CalibrationBench, VersionBasis
from .calibration import (
    POLY_DEGREE,
    StepDecision,
    max_feasible_step,
    search_direction,
    slice_polynomial,
)
from .exchange import (
    Bundle,
    Direction,
    Observation,
    Slice,
    Source,
    load_bundle,
    parse_bundle,
)
from .model import SparseCPModel
from .workspace import Workspace, WorkspaceExceeded

__all__ = [
    "Bundle",
    "CalibrationBench",
    "Direction",
    "Observation",
    "POLY_DEGREE",
    "Slice",
    "Source",
    "StepDecision",
    "SparseCPModel",
    "VersionBasis",
    "Workspace",
    "WorkspaceExceeded",
    "load_bundle",
    "max_feasible_step",
    "parse_bundle",
    "search_direction",
    "slice_polynomial",
]
