# 做菜短视频搜索

## 项目简介

支持以文本 / 图片作为查询，用 Qwen3-VL 统一向量空间对库里的视频向量做相似度检索，返回做菜短视频。

向量库使用 Zilliz Cloud（SDK: `pymilvus`），交互界面使用 Gradio。

## 安装

## 配置

## 数据处理

## 向量入库

在 `scripts/` 目录下执行：

```bash
python -m insert
```

默认会读取 `DATA_DIR/dish_embeddings.npy` 并入库。也可以指定模式：

```bash
python -m insert --npy /path/to/dish_embeddings.npy
python -m insert --mode encode
python -m insert --delete-exist
```

## 搜索

## 启动界面
