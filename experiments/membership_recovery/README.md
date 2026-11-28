# 归属超距恢复力对照

比较詹姆斯正式图中，成员相对于各节点字框的位置能否提示真实归属。A 使用 `reports/wordsea/james_cosine_cutoff` 的正式图。B 使用 `excess-recovery`，沿用 A 的记录、归属、294 对余弦边和其他布局条件。原边表取自 A 的 `layout.json`，保留所有余弦值和无边的 ID。冻结文件也保存 A 的产物哈希和原 BGE 编码配置。

B 从实测字框计算成员中心的最短距离 $d$。归一超距为 $u=\max(0,d-20\text{ px})/(40\text{ px})$。每条归属朝框上最近点施加大小为 $(28/2^{3/2})\min(u,1)$ 的恢复力，再乘原迭代系数和 `gravity`。上限取 A 的点引力边中点校准值，使用节点名义半字号 28 px。候选代价按每条归属取 $u^2/2$（$u\le1$）或 $u-1/2$（$u>1$），均值乘原 `gravity` 和 `field_cost_weight` 后从语义近邻重合率扣除。背景间距校正后，用成员原中心到移后字框的 $\min(u,1)$ 作为各真归属的成员跟随权重，沿用原加权平均和取整。

## 历史复现条件

在 `memory_graph-node-background` 使用 Windows、SimHei 和 Python 3.13.16 运行。下列命令记录当时的复现步骤，要求绘图源码和输入记录与 A 的冻结版本一致。当前詹姆斯可写库已调整节点标注和归属，出图还会回写字号与位置。复跑时使用与 A 的输入摘要匹配的历史记录，并给 B 及 A 的复跑结果指定新目录。 [A 的运行参数](../../reports/wordsea/james_cosine_cutoff/parameters.json)

```powershell
$a = 'reports/wordsea/james_cosine_cutoff'
$b = 'reports/wordsea/james_excess_recovery_replay'
$replay = '../draft/membership_recovery_a_replay'
$records = '../datasets/locomo_confounds_80/organized_v2/image_memories.json'
$neighbors = '../datasets/locomo_confounds_80/organized_v2/neighbors.json'

python -B -X utf8 -m unittest discover -s ../wordsea/tests -v

$layoutArgs = @(
  '--records', $records, '--neighbors', $neighbors, '--input-kind', 'formal',
  '--cosine-cutoff', '0.70', '--memory-semantic-strength', '0.5',
  '--node-size', '56', '--node-opacity', '0.15', '--text-size', '20', '--opacity', '0.5',
  '--node-gap', '12', '--overlap-limit', '0.20', '--axis-strength', '0.075',
  '--memory-axis-strength', '0', '--unassigned-axis-strength', '0', '--no-text-halo', '--no-center-unassigned',
  '--gravity', '0.75', '--seed', '0', '--restarts', '3', '--iterations', '96'
)
python -B -X utf8 -m memory_graph @layoutArgs --gravity-field rectangle --output $replay
python -B -X utf8 -m experiments.membership_recovery.compare verify-replay `
  --baseline $a --replay $replay

python -B -X utf8 -m memory_graph @layoutArgs --gravity-field excess-recovery --output $b
python -B -X utf8 -m experiments.membership_recovery.compare compare `
  --baseline $a --variant $b --records $records --neighbors $neighbors --output "$b/comparison.json"
```

复跑 A 校验完整坐标、指标和 PNG 哈希；通过后运行 B。`comparison.json` 逐项核对冻结边，并记录 52 条单归属的框距、并列及类别迁移，共有成员到每个字框的距离和名次，以及两组画布、语义近邻和避让指标。框内计数按条目与节点配对，左上边界计入，右下边界排除。独立读图记录单列为 `vision_reading.json`。现存几何对照结果和独立读图的执行状态可分别查阅。 [几何对照](../../reports/wordsea/james_cosine_cutoff_excess_recovery/comparison.json) · [读图记录](../../reports/wordsea/james_cosine_cutoff_excess_recovery/vision_reading.json)
