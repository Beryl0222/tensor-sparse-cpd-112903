"""端到端演示：解析交换包 -> 重建/损失/伴随 -> 切片 -> 校准步长。

在隔离模式下运行：
    python3 -I scripts/demo.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cpenergy import CalibrationBench, load_bundle  # noqa: E402


def main() -> None:
    bundle_path = Path(__file__).resolve().parents[1] / "inputs" / "exchange.json"
    bench = CalibrationBench(load_bundle(bundle_path))

    print("== 基线版本 cp-base / r0 ==")
    model = bench.build_model("cp-base", "r0")
    print("重建值:", np_round(model.reconstruct()))
    print("损失  :", round(model.loss(), 6))
    print("切片和:", {k: round(v, 6) for k, v in model.slice_values().items()})
    grad = model.physical_gradient()
    print("物理伴随 Q0:", np_round(grad["Q0"]), " Z0:", np_round(grad["Z0"]))
    print("工作区峰值单元:", model.workspace.peak, "/ 预算",
          bench.bundle.workspace_cells)

    print("\n== 修订版本 cp-cal / r1（只替换列出的观测与物理行） ==")
    cal = bench.build_model("cp-cal", "r1")
    print("Q0 行:", np_round(cal.physical["Q0"]), " m0 观测:", cal.obs_values["m0"])
    print("损失  :", round(cal.loss(), 6))

    for direction_id in ("revisit", "coupled"):
        print(f"\n== 方向 {direction_id} ==")
        decision = bench.search(direction_id)
        print("状态      :", decision.status)
        print("可用      :", decision.usable)
        print("范数截断  :", decision.norm_cut)
        print("评估次数  :", decision.evaluations)
        if decision.delivered is not None:
            print("交付步长  :", round(float(decision.delivered), 8),
                  " 间隙保证:", decision.gap)
        if decision.undecided_intervals:
            print("未判定区间:", decision.undecided_intervals)
        print("说明      :", decision.note)

    print("\n== 旧方向在新版本上必须重新确认 ==")
    revisit = next(d for d in bench.bundle.directions if d.id == "revisit")
    stale, reason = bench.direction_stale(
        revisit, factor_version="cp-cal", observation_version="r1"
    )
    print("stale:", stale, "| 原因:", reason)
    reconfirmed = bench.confirm_direction(
        revisit, factor_version="cp-cal", observation_version="r1"
    )
    print("重新确认结论:", reconfirmed.status, "|", reconfirmed.note)


def np_round(arr, digits=6):
    import numpy as np

    return [round(float(v), digits) for v in np.asarray(arr).ravel()]


if __name__ == "__main__":
    main()
