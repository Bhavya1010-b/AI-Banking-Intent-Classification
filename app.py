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


BANK_THEME = gr.themes.Soft(
    primary_hue=gr.themes.colors.indigo,
    secondary_hue=gr.themes.colors.emerald,
    neutral_hue=gr.themes.colors.slate,
    font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui", "sans-serif"],
    font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "ui-monospace", "monospace"],
).set(
    body_background_fill="#eef1f8",
    body_background_fill_dark="#0b1220",
    block_background_fill="white",
    block_background_fill_dark="#111a2e",
    block_border_width="1px",
    block_border_color="#e2e6f0",
    block_border_color_dark="#1f2a44",
    block_shadow="0 1px 3px rgba(15, 23, 42, 0.06)",
    block_radius="18px",
    block_label_text_weight="600",
    block_title_text_weight="700",
    button_primary_background_fill="linear-gradient(135deg, #0f2a6b 0%, #1d4ed8 100%)",
    button_primary_background_fill_hover="linear-gradient(135deg, #14337f 0%, #2563eb 100%)",
    button_primary_text_color="white",
    button_large_radius="12px",
    input_radius="12px",
)

CUSTOM_CSS = """
.gradio-container { max-width: 900px !important; margin: auto !important; }

.header-banner {
    background: linear-gradient(135deg, #081533 0%, #0f2a6b 55%, #1d4ed8 100%);
    border-radius: 20px;
    padding: 2.25rem 2rem;
    margin-bottom: 1.25rem;
    box-shadow: 0 12px 30px rgba(8, 21, 51, 0.28);
}
.header-banner .eyebrow {
    display: inline-flex; align-items: center; gap: .4rem;
    background: rgba(255,255,255,0.12); color: #dbe4ff;
    border: 1px solid rgba(255,255,255,0.18);
    border-radius: 999px; padding: .25rem .75rem;
    font-size: .74rem; font-weight: 600; letter-spacing: .05em; text-transform: uppercase;
    margin-bottom: .85rem;
}
.header-banner h1 {
    color: #ffffff !important; margin: 0 0 .4rem 0;
    font-size: 1.7rem; font-weight: 700; letter-spacing: -0.01em;
}
.header-banner p { color: #c7d3f7 !important; margin: 0; font-size: .95rem; line-height: 1.5; }

.trust-row { display: flex; gap: .6rem; margin-top: 1.1rem; flex-wrap: wrap; }
.trust-chip {
    display: inline-flex; align-items: center; gap: .4rem;
    background: rgba(255,255,255,0.08); color: #eef2ff;
    border: 1px solid rgba(255,255,255,0.16);
    border-radius: 10px; padding: .4rem .7rem; font-size: .8rem; font-weight: 500;
}

.section-label {
    font-size: .78rem; font-weight: 700; letter-spacing: .04em; text-transform: uppercase;
    color: #475569 !important; margin: 0 0 .5rem .1rem;
}
.dark .section-label { color: #94a3b8 !important; }

.security-note {
    display: flex; align-items: flex-start; gap: .55rem;
    background: #ecfdf5; border: 1px solid #a7f3d0;
    border-radius: 12px; padding: .7rem 1rem; font-size: .84rem; line-height: 1.4;
    margin-top: .75rem;
}
.security-note span, .security-note b { color: #065f46 !important; }
.dark .security-note {
    background: #052e1f; border-color: #14532d;
}
.dark .security-note span, .dark .security-note b { color: #86efac !important; }

footer.app-footer {
    text-align: center; color: #64748b !important; font-size: .8rem;
    margin-top: 1.5rem; padding-top: 1rem; border-top: 1px solid #e2e6f0;
}
footer.app-footer a { color: #1d4ed8 !important; text-decoration: none; font-weight: 600; }
.dark footer.app-footer { border-top-color: #1f2a44; }
.dark footer.app-footer a { color: #60a5fa !important; }
"""

HEADER_HTML = """
<div class="header-banner">
  <span class="eyebrow">🏦 AI Banking Assistant</span>
  <h1>Customer Query Intent Classifier</h1>
  <p>Describe a banking issue the way a customer would. A RoBERTa model fine-tuned with
  LoRA routes it to the right intent out of 77 categories — in real time, with any
  sensitive details redacted first.</p>
  <div class="trust-row">
    <span class="trust-chip">🔒 PII redacted before inference</span>
    <span class="trust-chip">🎯 92.05% accuracy</span>
    <span class="trust-chip">⚡ Instant response</span>
  </div>
</div>
"""

FOOTER_HTML = """
<footer class="app-footer">
  Built with RoBERTa + LoRA on Banking77 ·
  <a href="https://github.com/mkianih/ai-banking-intent-classifier" target="_blank">Code &amp; notebook</a> ·
  <a href="https://huggingface.co/mkianih/ai-banking-intent-classifier" target="_blank">Model weights</a>
</footer>
"""

with gr.Blocks(title="AI Banking Intent Classifier") as demo:
    gr.HTML(HEADER_HTML)

    gr.Markdown('<div class="section-label">Customer query</div>')
    input_box = gr.Textbox(
        show_label=False,
        placeholder="e.g. My card 4111 1111 1111 1111 was declined, can you help?",
        lines=3,
    )
    submit_btn = gr.Button("🔍 Classify query", variant="primary", size="lg")

    with gr.Row():
        with gr.Column():
            gr.Markdown('<div class="section-label">🔒 Sent to the model (PII redacted)</div>')
            redacted_box = gr.Textbox(
                show_label=False, interactive=False, lines=3,
                placeholder="Redacted text will appear here after you classify a query.",
            )
        with gr.Column():
            gr.Markdown('<div class="section-label">🎯 Predicted intent</div>')
            output_label = gr.Label(show_label=False, num_top_classes=5)

    gr.HTML(
        '<div class="security-note">🛡️ <span><b>Your privacy is protected.</b> Card numbers, '
        "CVVs, emails, phone numbers, and other identifying details are automatically "
        "redacted before your query is ever sent to the model.</span></div>"
    )

    submit_btn.click(fn=classify, inputs=input_box, outputs=[redacted_box, output_label])
    input_box.submit(fn=classify, inputs=input_box, outputs=[redacted_box, output_label])

    gr.Markdown('<div class="section-label" style="margin-top: 1.25rem;">Try an example</div>')
    gr.Examples(
        examples=[
            "My card 4111 1111 1111 1111 was declined, can you check my account?",
            "How do I exchange currency for my upcoming trip?",
            "I never received my new card, it's been two weeks",
            "Why was I charged twice for the same transaction? Email me at jane@example.com",
        ],
        inputs=input_box,
    )

    gr.HTML(FOOTER_HTML)

if __name__ == "__main__":
    demo.launch(theme=BANK_THEME, css=CUSTOM_CSS)
