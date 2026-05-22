# Milvus Workshop：Vibe Coding 手搓短视频搜索系统

> **目标**：2 小时内，全程通过和 AI 对话，从零搭建一个**做菜视频**搜索引擎——支持**文本 / 图片**（也可上传短视频）作为查询，用**向量相似度**在库里找到最相关的**做菜视频**；模型为**跨文本·图·视频**的统一向量空间（Qwen3-VL-Embedding）。
>
> **工具链**：Cursor + Zilliz Cloud + Qwen3-VL-Embedding-2B
>
> **核心理念**：你只需要描述「我需要什么」，AI 负责实现。不需要记 API、不需要写代码规格，用自然语言说清楚需求就好。

---

## 目录

1. [我们要做什么](#一我们要做什么)
2. [环境准备](#二环境准备)
3. [数据集说明](#三数据集说明)
4. [分步操作](#四分步操作)
  - Step 1: 项目初始化 & 数据准备
  - Step 2: Encoder 模块
  - Step 3+4: Zilliz Cloud 建表 & 数据入库
  - Step 5: 搜索模块
  - Step 6: 交互界面
5. [进阶探索（Bonus）](#五进阶探索bonus)
6. [常见问题](#六常见问题)
7. [核心概念速览](#七核心概念速览)
8. [总结 & Vibe Coding 实战技巧](#八总结--vibe-coding-实战技巧)

---

## 一、我们要做什么

搭建一个「**做菜视频**多模态搜索」demo：

- **以文搜视频**：输入「酸汤开胃」「低脂鸡胸肉怎么做」，返回语义相近的做菜短视频
- **以图搜视频**：上传成品图（或食材/步骤截图），返回做法相近的视频（依赖模型跨图-视频对齐）
- **以视频搜视频（可选）**：上传一段做菜片段，按视频向量找相似菜谱视频

### 技术架构

```
                         ┌───────────────────────────────────────────┐
                         │ Interface                                 │
                         │ text / image / video query input          │
                         │ result rendering (dish + score + media)   │
                         └──────────────┬─────────────────────▲──────┘
                                        │ query               │ top-k results
                                        ▼                     │
                         ┌────────────────────────────────────┴──────┐
                         │ Encoder                                   │
                         │ Qwen3-VL-Embedding-2B                     │
                         │ text / image / video -> 2048d embedding   │
                         └──────────────┬────────────────────────────┘
                                        │ embedding
                                        ▼
                         ┌───────────────────────────────────────────┐
                         │ Database (Zilliz Cloud)                   │
                         │ pk + video_vector + video_path only       │
                         │ ANN on video_vector (cross-modal query)   │
                         └────────────────▲──────────────────────────┘
                                          │ offline embeddings + metadata
                                          │
                         ┌────────────────┴──────────────────────────┐
                         │ Dataset                                   │
                         │ meta.json + images + videos               │
                         └───────────────────────────────────────────┘
```


| 模块            | 说明                                            |
| ------------- | --------------------------------------------- |
| **Dataset**   | 原始多模态数据（文本 / 图片 / 视频）                         |
| **Encoder**   | `Qwen3-VL-Embedding-2B`，统一编码为 2048d embedding |
| **Database**  | Zilliz Cloud，仅存视频向量与路径                        |
| **Interface** | 接收用户查询并展示搜索结果                                 |


> Workshop 中我们从底向上依次搭建：先准备 Dataset，再用 Encoder 生成向量，接着写入 Database，最后构建 Interface 实现搜索与展示。

---

## 二、环境准备

### 2.1 Vibe Coding

- **Cursor 或其他 vibe coding 工具安装并登录**：确认 Agent 模式可正常对话

### 2.2 Zilliz Cloud 账号

**步骤 1：注册账号**

访问 [Zilliz Cloud 注册页面](https://cloud.zilliz.com.cn/signup?utm_source=shenzhenworkshop&utm_medium=event&utm_campaign=shenzhenworkshop)

![注册](pics/signup.png)

**步骤 2：登录控制台**

注册成功后，登陆访问 [Zilliz Cloud 控制台](https://cloud.zilliz.com.cn/login)

**步骤 3：创建集群（Cluster）**

1. 点击 "创建集群" 按钮
2. 选择集群类型：
   - **Free**：免费使用，额度限制，适合学习和小型项目
   - **Serverless**：按需付费，自动扩展，适合开发和小型应用
   - **Dedicated**：独享资源，性能更稳定，适合生产环境
3. 选择区域：建议选择离你最近的区域（如：杭州、上海、北京）
4. 输入集群名称，例如 `workshop-demo`
5. 点击 "创建集群"
6. 记录：

  -  `CLUSTER_ENDPOINT`（形如 `https://in05-xxx.serverless.ali-cn-hangzhou.cloud.zilliz.com.cn`）
  - `TOKEN`（Cluster → Connect 页面获取）

![创建集群](pics/create_cluster.png)

### 2.2 Python

Python 3.10+，创建 venv:

```bash
python -m venv workshop-venv
```
### 2.3 模型

下载模型（如果用本地推理）：

```bash
# Hugging Face（完整权重目录，与仓库默认 MODEL_PATH 一致；需较大磁盘）
pip install huggingface-hub
huggingface-cli download Qwen/Qwen3-VL-Embedding-2B --local-dir ./models/Qwen3-VL-Embedding-2B

# ModelScope（国内镜像，整目录下载到同上路径）
pip install modelscope
modelscope download --model Qwen/Qwen3-VL-Embedding-2B --local_dir ./models/Qwen3-VL-Embedding-2B
```

### 2.4 数据准备

点击下载：[data.zip](https://zilliverse.feishu.cn/file/CwXWbmHxJohDAbxQltfcu3Byn2d)

**视频数据**

我们使用自建的中餐家常菜数据集，共 15 道菜；元数据见 `data/meta.json`。

```
data/
├── meta.json                    # 菜品元数据（不含向量）
├── dish_embeddings.npy          # 讲师提供的预计算向量（入库用）
├── 01/                          # 每道菜一个子目录（两位 id）
│   ├── 牛肉滑蛋.mp4             # 烹饪短视频（10-30s）
│   └── 牛肉滑蛋.png             # 封面 / 成品图（与视频同名不同后缀）
└── …
```

每条记录包含：`id`、`name`、`title`、`name_en`、`tags`、`youtube_id`、`video_file`、`image_file`。

**Embedding 数据**

讲师会提供预计算好的 `data/dish_embeddings.npy`（每条仅 `**video_path`（相对路径）** + `**video_vector`**，适配本Workshop中使用的Zilliz 表），**不需要你自己跑模型**。

Workshop 中我们会演示如何用 AI 准备生成 embedding 的脚本（理解原理），但视频数据入库时可直接使用提供的 `.npy`。

> 你也可以选择自己体验视频向量生成过程。

---

## 三、分步操作

> **Prompt 使用说明**：以下「参考 Prompt」是示例，不需要照抄。**用你自己的话描述需求**，这才是 vibe coding 的精髓。你要做的是想清楚「我需要什么」，然后自然地告诉 AI。

---

### Step 1: 项目初始化 & 数据准备（15 min）

**目标**：项目结构就位，数据可用。

**初始化项目**

参考 Prompt：

```
# 任务
初始化一个项目的**代码骨架**,后续我会逐个完善每个模块。本轮只搭架子。

# 项目简介
做菜短视频搜索:支持以 文本 / 图片作为查询,用 Qwen3-VL 统一向量空间对库里的「视频向量」做相似度检索,返回做菜短视频。
- 向量库:Zilliz Cloud (SDK: `pymilvus`)
- 交互界面:Gradio

# 目录结构(请严格按此生成,不要增减目录或文件)
./scripts
├── README.md
├── requirements.txt
├── .env.example
├── config.py              # 配置管理(pydantic-settings,从 .env 读取)
├── dataset/               # 处理原始数据(文本/图片/视频)
├── encoder/               # 封装模型,提供 text/image/video → embedding 接口
├── insert/                # 读取预计算向量,在 Zilliz Cloud 建表并插入
├── search/                # 调用 encoder 编码查询,查询 Zilliz Cloud 返回相似结果
└── app.py                 # Gradio 交互界面,支持文本/图片/视频搜索

# 本轮要做的
1. 按上面的结构创建所有文件和目录
2. `.env.example` 给出环境变量模板
3. `config.py` 用 `pydantic-settings` 写好配置类,字段先放:`ZILLIZ_URI`、`ZILLIZ_TOKEN`、`COLLECTION_NAME`
4. `requirements.txt` 列出依赖:`pymilvus`、`gradio`、`pydantic-settings`、`numpy`、`pillow`
5. `README.md` 写:项目简介、安装与配置步骤（当前缺少内容的部分用标题占位，内容留空）

# 本轮不要做
- 不要实现任何功能模块的业务逻辑,各模块目录下只保留空的 `__init__.py`
- 不要 mock 模型、不要编造数据、不要写测试
- 不要自作主张添加目录结构以外的文件(如 `.gitignore`、`pyproject.toml`、`utils/` 等),如果有建议,在最后用文字提出即可

# 输出要求
完成后用 2-3 句话总结你创建了哪些文件,以及有哪些可选建议。
```

通用约束：

```
# 通用约束(后续实现每个模块都遵守)
- 新依赖加到 requirements.txt
- 保持代码最简
- 不写测试、不加日志
- 不修改本模块以外的文件(在.env.example 和 config.py 加配置字段除外)
```

**实现 Dataset 模块**

参考 Prompt：

```
# 任务
实现 `./scripts/dataset/` 模块。先在 `config.py` 和 `.env.example` 加 `DATA_DIR`(默认 `"../data"`),并在`config.py`中将其解析为绝对路径。

# 功能
读取 `DATA_DIR/meta.json`,根据 id 返回视频或图片的**绝对路径**。

# meta.json 格式
list,每条记录如:
\```json
{
  "id": 1,
  "name": "牛肉滑蛋",
  "title": "孩子长身体要多吃牛肉,我每周换着花样做牛肉 #牛肉滑蛋做法",
  "name_en": "Beef with Scrambled Egg",
  "tags": "牛肉,蛋类,快手,下饭",
  "youtube_id": "LJ5g225SXQI",
  "video_file": "data/01/牛肉滑蛋.mp4",
  "image_file": "data/01/牛肉滑蛋.png"
}
\```
`video_file` / `image_file` 是相对`DATA_DIR`目录的路径。

# 额外约束
- 不做数据预处理、向量加载
```

---

### Step 2: Encoder 模块（15 min）

**目标**：实现 encoder 模块——封装 Qwen3-VL-Embedding-2B，提供统一的 text / image / video → embedding 接口。后续搜索时 app 会调用它。

**参考 Prompt**：

```
# 任务
实现 `./scripts/encoder/` 模块（如 `encoder.py` + `__init__.py` 导出 `Encoder`）。

# 配置
- 在`.env.example`中增加`MODEL_PATH`,指向本地 **Qwen3-VL-Embedding-2B** 目录（默认 `../models/Qwen3-VL-Embedding-2B`），并在 `config.py` 里转成绝对路径。

# 功能
`Encoder` 用上述 `MODEL_PATH` 加载模型，提供：
- `encode_text(text: str) -> np.ndarray`
- `encode_image(image_path: str) -> np.ndarray`
- `encode_video(video_path: str) -> np.ndarray`

返回值：`float32`、长度 **2048** 的向量。

# Instruction（跨模态）
文本 / 图 / 视频与库里的 **``video_vector``** 共用**一条英文 instruction**（常量即可），不要按模态各写一套。建议使用：

Represent the input for cross-modal retrieval against the cooking-video corpus.

# 输入校验
空白文本拒绝；图、视频路径须存在且能打开（图可先解码预检；视频至少一帧）。

# 性能参数
使用以下的 `Qwen3VLEmbedder` 构造参数（**仅 CPU** 推理；在封面/搜视频画质与耗时之间折中）：

| 项 | 值 |
|----|-----|
| `min_pixels` / `max_pixels` | 65536 / 786432 |
| `max_length` | 2048 |
| `max_frames` / `num_frames` | 8 / 8 |
| `fps` | 1.0 |
| `total_pixels` | 2097152 |

对外 `encode_`* 方法签名保持简单即可。

# 测试
在 `scripts/` 下临时写几行：用 `dataset` 取一条记录，对视频 / 封面和一句菜名分别调用三个 `encode_*`，确认输出长度为 2048，跑完删掉临时文件。
```

> **核心概念 — 向量 Embedding**
>
> Embedding 是把任意数据（文字、图片、视频）转成一组数字（向量）的过程。Qwen3-VL-Embedding 的核心能力是：不同模态的数据共享同一个 2048 维向量空间。「红烧肉」这三个字和一张红烧肉照片，它们的向量会彼此靠近。这是实现跨模态搜索的基础。

> **遇到报错？直接贴给 AI**
>
> 实测中常见的依赖问题：缺少 `qwen-vl-utils`、`torchvision`、`decord`。不需要自己查，把终端报错直接贴给 Agent，它会帮你安装并修复。

---

### Step 3 + 4: Zilliz Cloud 建表 & 数据入库（25 min）

**目标**：在 Zilliz Cloud 上建好 collection，把 .npy 中的向量和元数据全部插入。

**参考 Prompts**：

1. 建表

```
# 任务
实现 `./scripts/insert/` 中的建表逻辑。参考 https://docs.zilliz.com.cn/reference/python
使用 `config.py` 中的 `ZILLIZ_URI` / `ZILLIZ_TOKEN` / `COLLECTION_NAME`。

# 建表函数
`create_collection(delete_exist: bool = False)`:
- delete_exist=True:若集合已存在,先删除再重建
- delete_exist=False:若集合已存在,打印"集合 {name} 已存在,跳过创建"并直接返回
- 集合不存在时,两种情况都正常建表

# Schema
- pk: INT64, primary, auto_id=True
- video_vector: FLOAT_VECTOR, dim=2048, metric COSINE + AUTOINDEX
- video_path: VARCHAR(<=500), 与 meta.json 中 video_file 相对路径一致
```

2. 插入数据

```
# 任务
参考 https://docs.zilliz.com.cn/reference/python,在 `./scripts/insert/` 中实现数据插入,支持两种模式。插入前调用 `create_collection(delete_exist)`,确保表存在后再写入。

# 模式 1: 从 .npy 导入(默认)
`.npy` 是 0-d 对象数组,包裹一个 dict; **必须** `version>=2` 且 `schema=="zilliz_min_video"`（由根目录 `generate_embeddings.py` 生成）:
---
# 'video_file':           shape (N,)   object, 相对 DATA_DIR 的路径 -> 写入列 video_path
# 'embedding_video':    shape (N, 2048) float32 -> 写入列 video_vector
# 'dish_id':              shape (N,)   int64, 可选, 仅追溯 meta 不入库
---
按行组装后插入,**不需要读 meta.json**。

# 模式 2: 用 encoder 现算
读取 `DATA_DIR/meta.json`,对每条记录仅计算:
- video_vector = encoder.encode_video(<绝对路径>)
- video_path = dish["video_file"] 相对路径字符串
绝对路径由 dataset 模块提供。

# 入口:在 `scripts/` 下 `python -m insert`(通过 `insert/__main__.py`实现)
- `python -m insert`                        → npy 模式,默认路径 `DATA_DIR/dish_embeddings.npy`
- `python -m insert --npy <path>`           → npy 模式,指定路径
- `python -m insert --mode encode`          → encode 模式
- 加 `--delete-exist` 控制是否删表重建(默认 false)

插入完成后打印条数。

# 额外约束
- 在本轮中不要实际运行脚本插入数据
```

3. 更新README

```
更新README中数据导入的方法
```

**运行脚本**

1. 准备环境变量

```bash
cd ./scripts
cp .env.example .env
```

```
# 填写 .env
ZILLIZ_URI="https://in05-xxx.serverless.ali-cn-hangzhou.cloud.zilliz.com.cn"
ZILLIZ_TOKEN="your-api-key"
COLLECTION_NAME="cooking_videos"
```

2. 插入数据

```
python -m insert --npy ../../data/dish_embeddings.npy
```

> **核心概念 — 向量数据库 & 跨模态检索**
>
> 普通数据库存结构化数据，查询靠精确匹配。向量数据库存高维向量，查询靠「找最近的向量」——即找语义最相似的内容。
>
> 我们的设计：**每条做菜视频一行**，Zilliz 里只存 `**video_vector` + `video_path`**；查询侧用 **同一套 Qwen3-VL 指令空间** 把文本 / 图片 / 短视频编成向量，**一律与 `video_vector` 做 COSINE 近邻搜索**，体现「文本/图也能搜视频」的跨模态能力。Zilliz Cloud AutoIndex 为 `video_vector` 建索引即可。

---

### Step 5: 搜索模块（20 min）

**目标**：实现 search 模块，调用 encoder + 查询 Zilliz Cloud。

**参考 Prompt**：

```
# 任务
在 config.py 和 .env.example 加 `TOP_K`(默认 10)。实现 `./scripts/search/` 模块。
参考 https://docs.zilliz.com.cn/reference/python
使用 config.py 中的 `ZILLIZ_URI` / `ZILLIZ_TOKEN` / `COLLECTION_NAME` / `TOP_K`。

# 功能
`search(query, modality: Literal["text", "image"], top_k: int = TOP_K) -> list[dict]`:
1. 根据 modality 调用 encoder 的对应方法把 query 编码成 2048 维向量(与入库视频使用一致的跨模态 instruction)
   - text: query 是字符串
   - image: query 是文件路径
2. 用该向量**始终**查询集合的 `video_vector` 字段,metric type = COSINE
3. 返回 top-k 结果:每条至少含 **score**、**video_path**
```

> **核心概念 — 向量搜索 vs 关键词搜索**
>
> 关键词搜索是精确匹配字符串：搜「红烧肉」只能找到包含这三个字的结果。向量搜索理解语义：搜「好吃的肉菜」能找到「红烧肉」——即使文本里没有「好吃」二字。向量搜索找的不是「包含相同的词」，而是「意思最接近」的内容。

---

### Step 6: 交互界面（20 min）

**目标**：浏览器可访问的搜索页面，支持文本/图片/视频搜索。

**参考 Prompt**：

```
# 任务
实现 `./scripts/app.py`,用 Gradio 构建本地可访问的搜索界面。

# 文案
- 标题：做菜短视频搜索
- 风格：简洁、易懂
- 目标人群：访问该页面使用搜索引擎的用户

# 功能
文本搜索 / 图片搜索(查询侧二选一):
- 输入:文本框 或 文件上传(图片)
- 搜索按钮调用 `search(query, modality)`,返回 top-k(含 score/video_path)
- 结果区:按相似度分数从高到低排序，每行展示做菜短视频（每个视频尺寸为9:16） + 相似度分数（COSINE相似度，越大越相似）

# 入口
`python app.py` 启动,浏览器本地访问(0.0.0.0)。
```

想优化可以继续对话：

```
- 标题居中
- 搜索按钮挪到输入框下面
- 无搜索结果的时候,不占位或渲染结果展示区
```

> **核心概念 — Vibe Coding 迭代**
>
> 第一版不需要完美。先让功能跑起来，然后通过对话持续优化——「图片再大一点」「加个搜索耗时」「配色换一下」。这就是 vibe coding 的迭代方式：用自然语言不断打磨产品。

---

## 四、进阶探索（Bonus）

> 完成前面 6 步后如果还有时间，可以挑一个方向继续探索。这些都可以通过和 AI 对话来实现。

### 5.1 混合搜索（Hybrid Search）

目前我们的搜索只用了向量相似度（dense search）。Zilliz Cloud 还支持全文检索（Full Text Search / BM25）——把两者结合就是混合搜索，能同时利用语义理解和关键词匹配。

> **为什么混合搜索更好？** 纯向量搜索理解语义但可能漏掉精确关键词；纯关键词搜索精确但不懂同义词。混合搜索两者兼得——搜「宫保鸡丁」既能精确命中菜名，又能通过语义找到「辣子鸡」等相似菜品。

### 5.2 更多想法

- **过滤搜索**：按标签过滤（比如只搜「快手菜」标签的结果），体验向量搜索 + 标量过滤的组合
- **搜索结果解释**：让 AI 加一个功能，展示「为什么这道菜被匹配到」（比如显示 query 和 result 的向量距离）
- **更多数据**：扩充数据集，观察数据量增加后搜索效果的变化
- **部署上线**：把 Gradio 应用部署到云服务器

---

## 五、常见问题

### Embedding 相关（自己跑模型时）

> 大部分学员直接用讲师提供的 `dish_embeddings.npy`，无需自己跑模型。以下仅供有 GPU 想亲自体验的同学参考。


| 问题                                                      | 解决方案                           |
| ------------------------------------------------------- | ------------------------------ |
| `No module named 'qwen_vl_utils'`                       | `pip install qwen-vl-utils`    |
| `module 'torchvision.io' has no attribute 'read_video'` | `pip install decord`（视频解码必须）   |
| `[h264 @ ...] mmco: unref short failure`                | FFmpeg 解码警告，可忽略，不影响结果          |
| GPU 显存不够                                                | 减小 batchsize；视频降低 fps          |
| CPU 太慢                                                  | 每条视频约 10-30s，可先 `--limit 2` 试跑 |


### Zilliz Cloud 相关


| 问题                               | 解决方案                                 |
| -------------------------------- | ------------------------------------ |
| 连接失败                             | 确认 endpoint 有 `https://` 前缀；检查 Token |
| `ZILLIZ_URI` / `ZILLIZ_TOKEN` 未设 | 脚本会提示，按 `.env.example` 填写            |
| 搜索返回空                            | 插入后等 5-10s 让数据被索引                    |


### 通用问题


| 问题            | 解决方案                |
| ------------- | ------------------- |
| Agent 生成的代码报错 | 直接把报错信息贴给 Agent，让它修 |
| Agent 理解错了需求  | 更具体地描述需求，或者分步拆解     |
| 某一步卡住太久       | 举手问讲师，或跳到下一步        |


---

## 六、核心概念速览

### 多模态 Embedding

把文本、图片、视频映射到同一个向量空间。在这个空间里，语义相似的内容（不管是什么模态）彼此靠近。Qwen3-VL-Embedding-2B 生成 2048 维向量，原生支持文本、图片、视频三种模态。

### 向量搜索

在高维向量空间里找「最近邻」。和关键词搜索的区别：关键词搜索匹配字符串，向量搜索匹配语义。搜「酸辣开胃」能找到「酸辣汤」，因为它们在向量空间里距离很近。

### Zilliz Cloud

基于 Milvus 的全托管向量数据库服务。不需要自己运维，注册即用。AutoIndex 自动选择最优索引，不需要手动调 HNSW、IVF 等参数。和开源 Milvus 代码层面完全兼容（pymilvus 通用）。

### Vibe Coding

用自然语言描述需求。不是「AI 替你编程」，而是「你定义需求，AI 实现」。你需要懂需求分解和架构思维，AI 帮你省掉记 API 和敲代码的时间。

---

## 七、总结 & Vibe Coding 实战技巧

### 今天你学到了什么

1. **多模态 AI 不再遥远**：用一个 2B 参数的开源模型，就能把文本、图片、视频统一到同一个向量空间，实现跨模态搜索
2. **向量数据库是 AI 应用的基础设施**：从 embedding 生成到存储检索，Zilliz Cloud 提供了从入库到搜索的完整能力
3. **Vibe coding 改变了开发方式**：2 小时内从零搭建一个短视频检索 demo——核心工作是想清楚需求和架构，代码由 AI 生成

### Vibe Coding 实战技巧

这些技巧来自今天的实操和社区最佳实践：


| 技巧                 | 说明                                                                               |
| ------------------ | -------------------------------------------------------------------------------- |
| **先声明架构再动手**       | 第一个 prompt 就把项目模块列清楚（我们在 Step 1 做的），后续 Agent 不会跑偏                                |
| **描述「要什么」而非「怎么做」** | 说「实现 search 模块，调用 encoder 查询 Zilliz Cloud」，而不是「用 pymilvus 写一个函数调用 client.search」 |
| **一次只做一件事**        | 每个 prompt 聚焦一个模块。不要一次让 AI 生成整个项目，拆成 encoder → insert → search → app 逐步推进         |
| **报错直接贴给 AI**      | 不需要自己读错误信息、查 StackOverflow。把终端输出贴给 Agent，它会诊断并修复                                 |
| **给 AI 足够的上下文**    | 用 @文件名 引用具体文件，比如「参考 @meta.json 的字段结构」。上下文越精确，生成质量越高                              |
| **迭代优化而非一步到位**     | 先让功能跑起来，再通过对话打磨细节——「搜索结果加上相似度分数」「图片再大一点」                                         |
| **每步验证，及时提交**      | 每个模块做完跑一下验证，确认没问题再进入下一步。用 Git 保存每个可工作的版本                                         |


### 继续探索

- [Zilliz Cloud 文档](https://docs.zilliz.com) — 全文检索、混合搜索、过滤搜索等进阶功能
- [Qwen3-VL-Embedding-2B](https://huggingface.co/Qwen/Qwen3-VL-Embedding-2B) — 模型详情和更多用法
- [Cursor 文档](https://docs.cursor.com) — Agent 模式、Rules、技巧
- **迁移你的数据集**：把 `data/` 换成你自己的数据（商品图片、医学影像、文档截图……），核心代码几乎不用改

