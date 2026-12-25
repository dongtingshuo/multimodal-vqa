"""Run the reviewed BEiT-3 inference checkpoint, not a mock or API proxy."""
import functools
import os
from pathlib import Path

import gradio as gr
import torch
from huggingface_hub import hf_hub_download
from PIL import Image, ImageDraw

from vqa_project.answers import AnswerVocab
from vqa_project.config import DEFAULT_CONFIG, resolve_checkpoint_config
from vqa_project.engine import forward_model
from vqa_project.inputs import build_input_pipeline, encode_single_input
from vqa_project.model import build_model

try:
    import spaces
except ImportError:
    spaces = None


def gpu(duration):
    if spaces is not None and os.getenv("SPACE_ID"):
        return spaces.GPU(duration=duration)
    return lambda fn: fn


@functools.lru_cache(maxsize=1)
def load_model():
    local = os.getenv("VQA_CHECKPOINT_DIR")
    if local:
        checkpoint_path = Path(local) / "best.pt"
        tokenizer_path = Path(local) / "beit3.spm"
    else:
        checkpoint_path = hf_hub_download("TingshuoDong/beit3-base-vqa-v2", "best.pt")
        tokenizer_path = hf_hub_download("TingshuoDong/beit3-base-vqa-v2", "beit3.spm")
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    config = resolve_checkpoint_config(DEFAULT_CONFIG, state)
    answer_vocab = AnswerVocab(state["idx_to_answer"], normalization=state["answer_vocab_normalization"])
    pipeline = build_input_pipeline(config["model"], config["data"], tokenizer_path=tokenizer_path)
    model = build_model(config["model"], answer_vocab_size=len(answer_vocab), load_pretrained=False)
    model.load_state_dict(state["model_state"], strict=True)
    return model.eval(), pipeline, answer_vocab, config["data"]


@gpu(60)
def predict(image, question, count):
    if image is None or not question or not question.strip():
        raise gr.Error("Please supply an image and an English question.")
    if len(question) > 500:
        raise gr.Error("Please limit the question to 500 characters.")
    model, pipeline, vocabulary, config = load_model()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    try:
        batch = encode_single_input(
            pipeline, image.convert("RGB"), question.strip(), device,
            config["image_size"], config["max_question_length"],
        )
        with torch.inference_mode():
            probabilities = torch.softmax(forward_model(model, batch), dim=-1).squeeze(0)
            values, indices = probabilities.topk(min(int(count), len(vocabulary)))
            answers = [[vocabulary.decode(i.item()), float(v.item())] for v, i in zip(values, indices)]
    finally:
        model.to("cpu")
    return answers, f"BEiT-3 Base A · {device.type.upper()} · ranked fixed-vocabulary scores, not calibrated probabilities."


def sample():
    image = Image.new("RGB", (480, 480), "#f2eadb")
    draw = ImageDraw.Draw(image)
    draw.ellipse((110, 105, 370, 365), fill="#cd483b")
    return image


with gr.Blocks(title="VQA Studio") as demo:
    gr.Markdown(
        "# VQA Studio / 多模态视觉问答\n"
        "BEiT-3 Base A · English questions · 5000-answer vocabulary. "
        "Public VQA v2 validation score: 74.22. Model ranking scores are not confidence guarantees."
    )
    with gr.Row():
        image = gr.Image(value=sample(), type="pil", label="Image")
        with gr.Column():
            question = gr.Textbox(value="What color is the circle?", label="English question")
            count = gr.Slider(1, 10, value=5, step=1, label="Top-k answers")
            button = gr.Button("Run BEiT-3", variant="primary")
    results = gr.Dataframe(headers=["Answer", "Ranking score"], datatype=["str", "number"], interactive=False)
    status = gr.Textbox(label="Inference details", interactive=False)
    button.click(predict, [image, question, count], [results, status])

if __name__ == "__main__":
    demo.queue(default_concurrency_limit=1).launch()
