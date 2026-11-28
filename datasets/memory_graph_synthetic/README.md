# 记忆图合成验证数据

这组数据包含 3 个节点和 14 条普通记忆，以晨间咖啡、沿河慢跑和街巷摄影为主题。三个节点都有多个成员，`m009` 属于两个节点，`m010` 属于三个节点，`m012` 至 `m014` 无归属。

[绘图记录](image_memories.json)中的正文、关系值和颜色均为合成数据。[近邻表](neighbors.json)来自人工指定的五维向量，经 L2 归一化后计算余弦，每条保留五个近邻。该表用来验证布局，真实中文 BGE 结果见正式库运行记录。

在项目根目录运行以下命令。

```powershell
python -B -X utf8 -m memory_graph --records datasets/memory_graph_synthetic/image_memories.json --neighbors datasets/memory_graph_synthetic/neighbors.json --input-kind synthetic --output reports/memory_graph/synthetic_current
```
