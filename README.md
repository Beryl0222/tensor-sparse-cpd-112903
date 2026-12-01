# 能耗张量因子包

三阶能耗表由时段、设备与工况构成。低秩合成因子对不同模态可引用相同行。

`inputs/exchange.json` 是可离线使用的合成交换包，字段及单位见 [交换格式](交换格式.md)。解析交换包不需要设备、模型权重或额外数据。依赖使用 Python 3.11 与 NumPy 2.2.6。

```sh
python3 -m pip install -r requirements.txt
python3 -m unittest discover -s tests -v
```

## 模块结构

| 模块 | 职责 |
| --- | --- |
| `cpenergy/workspace.py` | 工作区单元记账与分块宽度；预算外的临时张量申请直接抛 `WorkspaceExceeded`，因此任何路径都不会物化完整三阶张量。 |
| `cpenergy/exchange.py` | 交换包解析与静态校验：物理行、视图绑定、来源列次序与倍率、观测、切片、修订与方向；同物理坐标的方向增量在此聚合。 |
| `cpenergy/model.py` | 稀疏 CP 重建、权重半平方损失、物理伴随（来源倍率乘回，别名贡献累加，含同一物理行在一项乘积中多次出现）、登记切片真实收缩和、候选步长直接判定。 |
| `cpenergy/calibration.py` | 切片收缩关于步长的 ≤3 次多项式、约束实根划分可行区间、二分夹逼最大可行步长；预算不足时返回优化端不可使用的未判定区间。 |
| `cpenergy/bench.py` | 校准台门面：因子/观测版本登记与修订链、版本依据快照回查、旧方向在新版本上的重新确认、面向另一批轴与记录的重建入口。 |

## 关键语义

- **零与缺测**：观测里的零是实际测量值，照常进入残差；未登记坐标才是缺测点，不参加损失。
- **列次序与倍率**：来源 `sources` 的 `columns` 可能与 `rank_ids` 次序不同（如 equipment 的 `[peak, base]`），逻辑因子按来源倍率构造，物理伴随乘回同一倍率。
- **别名与共享因子**：多个轴/局部行引用同一物理行时，物理伴随的各条路径全部累加；方向上的一次步长经共享行同时作用到所有别名，物理增量二范数只按物理坐标计一次。
- **切片**：切片值是盒体内**全部登记坐标**的重建和，不局限于观测点；按轴逐秩求和后收缩，分块计算。
- **步长交付**：`StepDecision.status == "feasible"` 时 `delivered` 已经当前模型直接判定合格，且与真实最大可行值的差 `gap <= step_atol`；`infeasible` 给出全区间不合格的证据，`undecided` 只列出仍未分清的候选区间，`usable` 为假，优化端不得使用。
- **版本**：修订只替换明确列出的观测值或物理行；更换选择方向所用的因子或观测版本后，`direction_stale` 标记旧方向失效，需经 `confirm_direction` 重新确认。`basis` 返回任一历史版本组合的构建依据快照。
- **工作区**：因子矩阵、物理行与结果梯度属于模型本体，不计工作区；临时张量与索引数组按同时存活单元记账。`large_axes` 规模（约 60 亿元素）下重建、伴随与切片仍只使用 `workspace_cells`（128）以内的峰值单元。

## 快速上手

```python
from cpenergy import CalibrationBench, load_bundle

bench = CalibrationBench(load_bundle("inputs/exchange.json"))
model = bench.build_model("cp-base", "r0")

model.reconstruct()          # 登记观测坐标上的稀疏重建
model.loss()                 # 权重 * 半平方残差和
model.physical_gradient()    # 物理行伴随（别名累加、倍率乘回）
model.slice_values()         # 登记切片的真实收缩和

decision = bench.search("coupled")
if decision.usable:
    step = decision.delivered   # 已直接验证合格，gap <= step_atol
```
