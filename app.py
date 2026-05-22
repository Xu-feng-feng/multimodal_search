from __future__ import annotations

from pathlib import Path

import gradio as gr

from config import settings
from search import search

RESULT_SLOTS = settings.TOP_K


def _toggle_inputs(modality: str):
    return (
        gr.update(visible=modality == "text"),
        gr.update(visible=modality == "image"),
        gr.update(visible=modality == "video"),
    )


def _empty_result():
    return gr.update(value=None), ""


def _render_results(results: list[dict]):
    updates = []
    for idx in range(RESULT_SLOTS):
        if idx < len(results):
            item = results[idx]
            updates.extend(
                [
                    gr.update(value=item["video_path"]),
                    (
                        f"**{item['name']}**\n\n"
                        f"Score: `{item['score']:.2f}`\n\n"
                        f"`{item['title']}`"
                    ),
                ]
            )
        else:
            updates.extend(_empty_result())
    return updates


def _run_search(modality: str, text_query: str, image_query: str | None, video_query: str | None):
    if modality == "text":
        query = text_query
    elif modality == "image":
        query = image_query
    else:
        query = video_query

    results = search(query, modality=modality, top_k=RESULT_SLOTS)
    if not results:
        message = "未找到结果"
    else:
        message = f"找到 {len(results)} 条结果"
    return (message, *_render_results(results))


def build_demo():
    with gr.Blocks(title="做菜短视频搜索") as demo:
        gr.Markdown("# 做菜短视频搜索")
        gr.Markdown("文本 / 图片 / 视频检索的本地演示界面。")

        modality = gr.Radio(
            choices=["text", "image", "video"],
            value="text",
            label="查询类型",
        )

        with gr.Column():
            text_query = gr.Textbox(label="文本查询", placeholder="输入菜名、食材或描述")
            image_query = gr.Image(type="filepath", label="图片查询", visible=False)
            video_query = gr.Video(label="视频查询", visible=False)

        search_btn = gr.Button("搜索")
        status = gr.Markdown()

        result_videos = []
        result_texts = []
        for idx in range(RESULT_SLOTS):
            with gr.Row():
                video = gr.Video(label=f"结果 {idx + 1}", interactive=False)
                text = gr.Markdown()
                result_videos.append(video)
                result_texts.append(text)

        modality.change(
            fn=_toggle_inputs,
            inputs=modality,
            outputs=[text_query, image_query, video_query],
        )

        search_btn.click(
            fn=_run_search,
            inputs=[modality, text_query, image_query, video_query],
            outputs=[status, *sum([[v, t] for v, t in zip(result_videos, result_texts)], [])],
        )

    return demo


if __name__ == "__main__":
    build_demo().launch(server_name="0.0.0.0", server_port=12345)
