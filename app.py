"""Gradio demo: classify a banking customer query, redacting PII before inference."""

from pathlib import Path

import gradio as gr
import joblib
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.inference import predict_safe

# Trained locally into models/ (gitignored) by the notebook. When that folder isn't
# present — e.g. on a freshly cloned Space — fall back to the published Hub model repo.
BASE_DIR = Path(__file__).parent
LOCAL_MODEL_DIR = BASE_DIR / "models" / "roberta_lora_merged"
LOCAL_LABEL_ENCODER_PATH = BASE_DIR / "models" / "mlp" / "label_encoder.joblib"
HF_MODEL_REPO = "mkianih/ai-banking-intent-classifier"

DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

if LOCAL_MODEL_DIR.exists():
    model_source = str(LOCAL_MODEL_DIR)
    label_encoder_path = LOCAL_LABEL_ENCODER_PATH
else:
    model_source = HF_MODEL_REPO
    label_encoder_path = hf_hub_download(HF_MODEL_REPO, filename="label_encoder.joblib")

tokenizer = AutoTokenizer.from_pretrained(model_source)
model = AutoModelForSequenceClassification.from_pretrained(model_source).to(DEVICE)
model.eval()
label_encoder = joblib.load(label_encoder_path)


def classify(text: str):
    if not text or not text.strip():
        return "", {}
    redaction, predictions = predict_safe(text, model, tokenizer, label_encoder, DEVICE, top_k=5)
    return redaction.redacted_text, {intent: prob for intent, prob in predictions}


with gr.Blocks(title="Banking Intent Classifier") as demo:
    gr.Markdown(
        "# Banking Intent Classifier\n"
        "RoBERTa fine-tuned with LoRA on [Banking77](https://huggingface.co/datasets/PolyAI/banking77) "
        "(77 customer-support intents). Any PII in your query — card numbers, emails, phone "
        "numbers, etc. — is redacted before the text ever reaches the model."
    )
    input_box = gr.Textbox(
        label="Customer query",
        placeholder="e.g. My card 4111 1111 1111 1111 was declined, can you help?",
        lines=3,
    )
    submit_btn = gr.Button("Classify", variant="primary")
    with gr.Row():
        redacted_box = gr.Textbox(label="Text sent to the model (after PII redaction)", interactive=False)
        output_label = gr.Label(label="Predicted intent", num_top_classes=5)

    submit_btn.click(fn=classify, inputs=input_box, outputs=[redacted_box, output_label])
    input_box.submit(fn=classify, inputs=input_box, outputs=[redacted_box, output_label])

    gr.Examples(
        examples=[
            "My card 4111 1111 1111 1111 was declined, can you check my account?",
            "How do I exchange currency for my upcoming trip?",
            "I never received my new card, it's been two weeks",
            "Why was I charged twice for the same transaction? Email me at jane@example.com",
        ],
        inputs=input_box,
    )

if __name__ == "__main__":
    demo.launch()
