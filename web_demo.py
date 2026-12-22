# web_demo.py
import gradio as gr
import numpy as np
import json, os
from PIL import Image
from clip import CLIP
from preprocess_image import PreprocessImage

preprocessor = PreprocessImage()
model = CLIP()

def load_gallery():
    with open("demo_data/cases.json", "r", encoding="utf-8") as f:
        data = json.load(f)
    gallery_list = data["gallery"]
    img_paths = []
    captions = []
    for item in gallery_list:
        p = os.path.join("demo_data", item["image"])
        img_paths.append(p)
        captions.append(item["caption"])
    return img_paths, captions

gallery_imgs, gallery_captions = load_gallery()


def text_search(text, top_k):
    # 文搜图：直接传路径给 encode_image，匹配你clip.py原生接口
    text_feat = model.encode_text(text)
    score_list = []
    for path in gallery_imgs:
        img_feat = model.encode_image(path)
        sim = model.similarity(img_feat, text_feat)
        score = float(np.squeeze(sim))
        score_list.append((score, path))
    score_list.sort(reverse=True, key=lambda x: x[0])
    out_paths = [p for s, p in score_list[:top_k]]
    return out_paths


def image_search_with_scores(upload_img, top_k):
    if upload_img is None:
        return [], "请上传图片"

    pil_img = Image.fromarray(upload_img).convert("RGB")

    import tempfile
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
        pil_img.save(tmp, format="JPEG")
        tmp_path = tmp.name

    img_feat = model.encode_image(tmp_path)
    os.unlink(tmp_path)

    score_list = []
    for path in gallery_imgs:
        candidate_feat = model.encode_image(path)
        sim = model.similarity(img_feat, candidate_feat)
        sim_value = float(np.squeeze(sim))
        score_list.append((sim_value, path))

    score_list.sort(reverse=True, key=lambda x: x[0])
    out_paths = [p for s, p in score_list[:top_k]]
    result_text = "\n\n".join([
        f"图片：{os.path.basename(p)}\n相似度：{s:.3f}"
        for s, p in score_list[:top_k]
    ])
    return out_paths, result_text


with gr.Blocks(title="NumPy CLIP · 图文检索") as demo:
    gr.Markdown("# NumPy CLIP · 图文检索")
    gr.Markdown("学生版 · 10 张图片 / 10 条 caption | 本地运行，无需联网")

    with gr.Tabs():
        with gr.TabItem("英文文字"):
            txt_input = gr.Textbox(label="英文描述或问题", placeholder="a woman")
            topk_drop = gr.Dropdown([1, 2, 3, 5, 10], value=5, label="每类提示结果数")
            btn_text = gr.Button("开始检索")
            out_gallery = gr.Gallery(label="图片结果")
            btn_text.click(text_search, inputs=[txt_input, topk_drop], outputs=out_gallery)

        with gr.TabItem("上传图片"):
            img_input = gr.Image(label="上传图片")
            topk_drop2 = gr.Dropdown([1, 2, 3, 5, 10], value=5, label="返回图片数量")
            btn_img = gr.Button("开始检索")
            out_gallery2 = gr.Gallery(label="相似图片结果")
            out_text = gr.Textbox(label="相似度信息")
            btn_img.click(
                image_search_with_scores,
                inputs=[img_input, topk_drop2],
                outputs=[out_gallery2, out_text]
            )

    gr.Markdown("模型：真实微调的 OpenCLIP ViT-B/32\n引擎：NumPy、CPU\n结果：最相似图片与已有英文 caption 的匹配结果")


if __name__ == "__main__":
    demo.launch()