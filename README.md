# 辞海 WordSea 记忆系统

> **WordSea**: 基于二维空间布局与多模态视觉上下文的 LLM 记忆系统实验。为你的伙伴在上下文中开辟一块天地。
> Exploring 2D spatial layouts and visual context as associational memory for LLM agents.

---

## 零、辞海记忆系统是什么

**辞海（WordSea）** 是使用多维度记忆节点辅助记录记忆条目，并将记忆节点和条目共同按规则渲染成图片，投放到 LLM 上下文，成为 LLM 底层联想记忆，辅助 LLM 回忆的记忆方式。

**声明** 本人非专业程序员，业余零散时间vibe coding制作，由防御龙倾情打造代码，极其猫极其润色提示词，不保证代码质量逻辑。目前版本是最低可运行版本，并非学术用途，完完全全的草台班子。 

### 视觉展示（Sample Gallery）

在当前实现中，系统基于语义近邻向量场与物理引力排版，在每次会话周期自动生成三张反映不同认知维度的全局记忆星图：

| 时间维度星图 (`time.png`) | 好坏体验维度星图 (`goodness.png`) | 与我的关系维度星图 (`relationship.png`) |
| :---: | :---: | :---: |
| <img src="reports/wordsea_formal_instance/time.png" width="260" alt="时间图"/> | <img src="reports/wordsea_formal_instance/goodness.png" width="260" alt="好坏体验图"/> | <img src="reports/wordsea_formal_instance/relationship.png" width="260" alt="与我的关系图"/> |

同时支持单一关系维度的紧凑合成图验证（`memory_graph.png`）：

<p align="center">
  <img src="reports/wordsea_synthetic_instance/memory_graph.png" width="480" alt="合成单图示例"/>
</p>

---

## 一、记忆节点是什么，如何储存？（记忆库设计）

人们在回忆模糊信息时，会通过记忆中的蛛丝马迹去唤醒或联想出目标记忆，记忆节点旨在模仿人类在回忆时所使用的逻辑过程。记忆节点本身是一条记忆深刻、容易想到的记忆条目，它本身关联或串起许多子记忆；当人们想起它时，也会加深与其关联记忆的印象。

### 1.1 名称定义与存储方式

#### 1.1.1 记忆条目
记忆条目的储存包含几大类：
- **ID**：普通记忆用 `m` 前缀，节点用 `n` 前缀；
- **记忆详细内容**：真实的事件文本与语境；
- **与维度相关的属性值**：描述值、印象深度等；
- **与图像相关的属性值**：十六进制颜色、简写词（单行显示简述）、字号大小等；
- **归属（Memberships）**：与节点的双向关联链路；
- **遗忘度相关参数**：半衰期、可回忆度、上次强化时间戳。

##### 维度与印象深度 $I$
维度是人为给定的，可以调整。它的定义是**记忆蕴含的易联想、广泛的、能作为回忆线索的属性**。

| 维度 | 属性值 | 注解 |
| :--- | :--- | :--- |
| **时间** | 带时区的 ISO `起点`、`终点` 和 $I$ | 记忆发生的时间区间与清晰度 |
| **好** | 0～1 的 `值` 和 $I$ | 主体的好坏体验评价 |
| **与“我”的关系** | 0～1 的 `值` 和 $I$ | 该事物对我的影响有多大，与我的联系有多紧密。<br>更重要地表示该事物“有它或没它下‘我’会改变多少”。如果仅拥有一支笔，且未承载特殊情感，其值也只能是中等偏下 |

> **表注**： $I \in [0, 1]$ 表示印象深度，每个维度都有自己的 $I$ ，表达该记忆的这个属性记得有多清晰、准确。并不是重要度或遗忘度。属性值决定波包中心位置，印象深度 $I$ 越大，波包越集中。

##### 维度波包（Wavepackets）（个人兴趣，可能是最没用的一块）
波包表达记忆在该属性下的可能值分布，峰值为 1。「好」和「与我的关系」使用高斯波包，中心 $\mu$ 为属性值，量程 $R$ 为上界减下界。半高半宽 $h$ 随印象深度 $I$ 增大而缩小：

$$
h(I) = R [0.05 + 0.45(1-I)], \quad W(x) = 2^{-\left(\frac{x-\mu}{h}\right)^2}, \quad \sigma = \frac{h}{\sqrt{2\ln 2}}
$$

当 $I$ 从 0 到 1 时， $h$ 从量程的 50% 缩至 5%。「与我的关系」取 $R = 1$ ，「好」使用数据集约定的量程。

时间波包由时间区间 $[a,b]$ 得到。中间的平台为 $[a+\sigma, b-\sigma]$ ，宽度为 $I(b-a)$ ，两侧接标准差为 $\sigma$ 的高斯尾部。 $I=0$ 时为纯高斯， $I=1$ 时为矩形：

$$
T = b - a > 0, \quad \sigma = \frac{(1-I)T}{2}, \quad I = \mathrm{clamp}\left(1 - \frac{E}{T}, 0, 1\right)
$$

$T$ 是记忆自身跨度， $E$ 是估计的时间误差长度（秒）。当 $E \le T$ 时， $\sigma = E/2$ 。时间可以精确到秒，估计误差由 $I$ 表达。

判断两个条目在某个维度上是否有覆盖，目前使用**半高区间是否相交**（相切也通过）。「好」和「与我的关系」取 $[\mu-h, \mu+h]$ 与有效量程的交集；时间从平台两端各向外扩展 $\sqrt{2\ln 2} \cdot \sigma$ 得到半高区间。

#### 1.1.2 节点与归属
记忆节点本身也是一条有内容的记忆，在一个（或多个维度？）上关联普通记忆。
- 普通记忆的 `归属` 保存关联节点的 `n` ID 数组；
- 节点的 `归属` 保存普通记忆成员的 `m` ID 数组。
同一维度下的某个记忆允许被多个节点归属（例如一份清淡蒸鱼套餐可以同时归入「我喜欢的正餐」与「我喜欢的清淡食物」）。同一对条目在多个维度成立时只保存一对关联。

> **如何形成节点（理论设想）**：
> - **硬性要求**：在该维度的印象深度 $I > 0.8$ ；
> - **增设节点**：一种规律事件现象反复出现、记忆条目在某处群聚却没有节点等情况下，可增设节点；
> - **记忆晋升**：某个记忆显著性极高、极易被想起且与大量记忆关联时，可将其晋升为节点；
> - **手动增加**：用户或熟练 LLM 要求显式增加节点。

---

## 二、记忆动力学与运作机制

### 2.1 写入与节点关联
1. **创建记忆条目**：LLM 直接写出记忆条目文本内容，并填写各维度参数初值；
2. **关联节点**：使用本地密集向量检索语义召回最相关的候选节点，由 LLM 判断归属，并原子化更新双向关联。

### 2.2 遗忘度、回忆强化与半衰期
普通条目和显著节点各自保存三个动力学状态：上次写入或成功强化的时刻 $t_0$ 、该时刻的可回忆度 $R_0$ 、当前半衰期 $H$ 。新记忆以写入时刻为 $t_0$ ，取初始可回忆度 $R_0 = 1$ ，初始半衰期 $H_0=3.5$ 天，半衰期上限 $H_{\max}$ 暂取 90 天。

在时刻 $t$ 读取记忆时，令 $\Delta t = t - t_0 \ge 0$ ：

$$
q = 2^{-\Delta t / H}, \quad R(t) = R_0 q, \quad F(t) = 1 - R(t)
$$

每经过一个自身半衰期，可回忆度降为原来的一半。直接用到一条记忆时，**补回该记忆当前可回忆度缺口的 60%**；同时，半衰期按自上次写入以来消退的相对比例 $1-q$ 延长：

$$
R^+ = R^- + 0.6(1 - R^-), \quad H^+ = \min(H_{\max}, H(2-q)), \quad (t_0, R_0, H) \leftarrow (t, R^+, H^+)
$$

### 2.3 语义相关度
两个记忆直接的相关度由语义向量重合分和维度分共同决定。记忆图使用本地中文 BGE 模型编码，提取正文向量的余弦相似度（Cosine Similarity），仅高于阈值（默认 0.70）的记忆对产生力导向引力约束。

---

## 三、在上下文中使用多模态图像

### 为什么使用图像

图像所储存的文字量在同等 token 下可以非常巨大，再加上图片本身又包含颜色、位置关系、大小等多维信息，所储存实际信息量远大于文字。同时文字间可以有一定透明度，使字体重合模糊，进一步压缩了字体（也不怎么影响 LLM 判断？待验证），更同时模拟了人类记忆的模糊过程。展示过程并不需求精确，只需简单表达大体关系即可，坐标轴只是辅助理解作用。重叠和看不清正是本库的目标，这正是达到让某些快被遗忘的词条，必须让模型花更多注意力去解读的目的，以模拟人类记忆，所以可能不同的模型适配度不一样，需要手动调整，目前使用gemini 3.8验证。

### 3.1 图像相关的属性值
- **简单描述**：记忆条目的核心关键词，上限 10 个字，直接在图上作为文字标签呈现；
- **颜色**：为主观情感与分类提供直感视觉维度；
- **动态字号**：由记忆类型和出图时的即时可回忆度 $R(t)$ 共同确定：

| 类型 | 字号公式（px） | $R = 0$ （完全遗忘） | $R = 0.5$ （半衰） | $R = 1$ （完全清晰） |
| :--- | :--- | :---: | :---: | :---: |
| **普通记忆条目** | $\mathrm{round}(8 + 8R)$ | 8 px | 12 px | 16 px |
| **显著记忆节点** | $\mathrm{round}(16 + 16R)$ | 16 px | 24 px | 32 px |

两类在 16 px 处平滑相接。条目被反复强化后，半衰期延长，将在较大字号上保持更长时间。

- **透明度与白边保护**：当前默认背景节点为 25% 不透明度，普通条目为 50% 不透明度。为防止前景小字被背景大字或相邻文字吞没，系统在前景文字周围渲染 1 像素淡灰色描边（Text Halo，#E6E6E6），实现多层文字无损叠放。

### 3.2 渲染图像的方式
1. **力导向引力场求解**：正文经本地 BGE 编码保留语义近邻，节点作为大字背景构建引力椭圆（`glyph-ellipse`），将所属子记忆拉向自身领域，非从属记忆相互排斥，前景累计遮盖率默认限制在 20% 以内；
2. **三维独立排版与坐标回写**：时间、好、与我的关系三张图独立求解二维布局，出图后把实际文字框（`left`, `top`, `right`, `bottom`）和字号整批回写记录库；
3. **刻度与轴向插值**：时间轴以会话时刻为 `0（现在）`，采用带符号的对数小时比例 $\mathrm{sgn}(h)\log(1+|h|)$ ，未来在上、过去在下，标定 1天、1周、1月、1年；标量轴标定 0、0.5、1，由真实数据点自适应插值锚定。

---

## 四、项目结构

```text
wordsea/
├── wordsea/                     # 核心算法库（纯 Python 实现）
│   ├── wavepackets.py          # 高斯波包与时间区间波包物理计算
│   ├── layout.py               # 二维力导向物理场布局求解器
│   ├── render.py               # Windows GDI 黑体渲染与 PNG 图像合成
│   ├── forgetting.py           # Ebbinghaus 遗忘曲线与动态半衰期计算
│   ├── dimensions.py           # 三维轴向映射与分图规则
│   ├── inputs.py               # 记忆记录结构校验、解析与强化接口
│   ├── local_encoder.py        # 本地 BGE 密集向量模型推理
│   ├── neighbors.py            # 余弦相似度近邻图计算
│   ├── organization.py         # 波包覆盖判定与母子节点双向归属
│   ├── __main__.py             # 命令行 CLI 入口
│   └── tests/                  # 自动化回归单元测试套件（57 组测试）
├── agent/                      # Agent 宿主扩展适配层
│   ├── context.ts              # WordSea 上下文管理与生命周期控制
│   ├── tools.ts                # 工具注册入口（remember, reinforce, correct）
│   ├── store.py                # 跨进程数据交互与原子化更新存储
│   └── prompts/                # 工具提示词与 JSON 参数规范
├── datasets/                   # 基准与公开评测数据集
│   ├── locomo_confounds_80/    # 80 条带混淆项的标准评测集及校验脚本
│   └── memory_graph_synthetic/ # 3 个合成节点和 14 条合成普通记忆
├── experiments/                # 评测与对照实验
│   └── membership_recovery/    # 归属位置对照分析（compare.py）
├── reports/                    # 样图及相应布局和参数
├── AGENTS.md                   # 维护与开发规范
└── README.md                   # 本说明文档
```

---

## 五、快速开始（Quickstart）

### 5.1 环境要求
- **Python**: 3.12 或更新版本
- **操作系统**: Windows（使用 Windows GDI 原生黑体 `SimHei` 进行文字度量与排版）
- **基础依赖**: Python 标准库即可运行单元测试及基于预生成近邻表的排版。现场计算语义向量需要安装 `numpy`、`torch` CPU 版及 `transformers`，并准备本地模型权重。

### 5.2 运行回归测试
在仓库根目录执行以下命令，验证所有算法、波包与渲染逻辑：

```powershell
python -B -X utf8 -m unittest discover -s wordsea/tests -v
```

### 5.3 命令行出图示例

绘图会修改输入记录的字号和坐标。下面的命令把记录副本和输出放在 Git 忽略的 `runtime/wordsea-examples/` 中。

#### 示例 1：使用极简合成数据快速验证（单图）
```powershell
$demo = 'runtime/wordsea-examples'
New-Item -ItemType Directory -Force $demo | Out-Null
Copy-Item datasets/memory_graph_synthetic/image_memories.json "$demo/synthetic-records.json"
python -B -X utf8 -m wordsea `
  --records "$demo/synthetic-records.json" `
  --neighbors datasets/memory_graph_synthetic/neighbors.json `
  --input-kind synthetic `
  --output "$demo/synthetic"
```

#### 示例 2：全量生成三维星图（时间 + 好坏评价 + 与我的关系）
```powershell
$demo = 'runtime/wordsea-examples'
New-Item -ItemType Directory -Force $demo | Out-Null
Copy-Item datasets/locomo_confounds_80/organized_v2/image_memories.json "$demo/formal-records.json"
python -B -X utf8 -m wordsea `
  --records "$demo/formal-records.json" `
  --neighbors datasets/locomo_confounds_80/organized_v2/neighbors.json `
  --time-origin '2022-11-07T20:57:00+08:00' `
  --seed 0 `
  --input-kind formal `
  --output "$demo/formal"
```

#### 示例 3：启用本地 BGE 模型即时编码
若本地存有 `bge-base-zh` 权重，可省略 `--neighbors`，直接指定 `--model` 实时计算向量：
```powershell
$demo = 'runtime/wordsea-examples'
New-Item -ItemType Directory -Force $demo | Out-Null
Copy-Item datasets/locomo_confounds_80/organized_v2/image_memories.json "$demo/bge-records.json"
python -B -X utf8 -m wordsea `
  --records "$demo/bge-records.json" `
  --model ./models/bge-base-zh `
  --time-origin '2022-11-07T20:57:00+08:00' `
  --cosine-cutoff 0.70 `
  --input-kind formal `
  --output "$demo/bge"
```

---

## 六、接入 Agent 与大模型（只是我用的omp，按理来说应该其他agent都比较好接入）

`agent/` 目录提供了将 WordSea 接入 TypeScript / Node / Bun 智能体宿主（如 OMP）的代码：

### 核心工具集
1. **`wordsea_remember`（写入）**：支持两步式写入——先用 `candidates` 召回语义相关的母节点，再由 Agent 填写属性打分并执行 `write`；
2. **`wordsea_reinforce`（反馈）**：当 Agent 在交流中实际回忆起图中的某条记忆时，传入该记忆在当前图像中的坐标范围，触发半衰期动态延长与可回忆度补全；
3. **`wordsea_correct`（召回与修正）**：支持传入自然语言 `query` 进行全库 BGE 向量密集检索，或传入 `target_id` 精确修改记忆正文、时间窗口延展与归属重新挂载。

### 环境变量配置
| 环境变量 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `WORDSEA_DIR` | `./runtime/wordsea` | 存放运行时记忆记录、图片与布局 JSON 的可写目录 |
| `WORDSEA_PYTHON` | `python` | 具备 PyTorch CPU 与 Transformers 环境的 Python 解释器路径 |
| `WORDSEA_MODEL` | `./models/bge-base-zh` | 本地中文 BGE 向量模型权重目录 |
| `WORDSEA_SEED` | `datasets/locomo_confounds_80/organized_v2/image_memories.json` | 首次初始化记忆库时使用的种子 JSON。自用记忆数据可放在 Git 忽略的 `datasets/private/` 中 |

---

## 七、下一步与探究方向（Roadmap）
- 原文中 `（？）` 的地方都是不确定的地方，或下一步探究方向，可以斟酌。
- 写一个让ai能真正能用懂系统的提示词，强化记忆书写规范，赋值规范
- 可扩展agent主导的自动生成维度，维度甚至可以不是一个总括性的，甚至一本小说，一个工作架构项目。

---

## License

WordSea 原创代码和文档采用 [MIT 许可](LICENSE)。`datasets/locomo_confounds_80/` 中的 LoCoMo 衍生数据，以及用它生成的 `reports/wordsea_formal_instance/` 布局和样图，沿用 LoCoMo 的署名与非商业条款。 [数据来源、改动和许可](datasets/locomo_confounds_80/README.md#来源与许可)
