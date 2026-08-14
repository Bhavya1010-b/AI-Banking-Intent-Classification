# Banking Intent Classifier

An end-to-end NLP system that classifies customer banking queries into one of 77 intents
([Banking77](https://huggingface.co/datasets/PolyAI/banking77)), comparing a TF-IDF + MLP
baseline against `roberta-base` fine-tuned with **LoRA** (Low-Rank Adaptation), with a
PII-redaction layer in front of inference.

**Live demo:** https://huggingface.co/spaces/mkianih/ai-banking-intent-classifier
**Model weights:** https://huggingface.co/mkianih/ai-banking-intent-classifier
**Notebook:** [`notebooks/banking_classification_BERT.ipynb`](notebooks/banking_classification_BERT.ipynb)

## Business understanding

Support teams triage a high volume of free-text customer queries. Automatically routing
each query to the right intent category speeds up first response and reduces manual
triage load — this project builds and compares two models for that task, plus a
production-shaped PII-redaction layer for handling sensitive financial data safely.

## Results

| Model | Accuracy | Macro F1 | Weighted F1 |
|---|---|---|---|
| TF-IDF + MLP (baseline) | 88.44% | 88.55% | 88.55% |
| RoBERTa + LoRA (4 epochs) | 92.05% | 92.05% | 92.05% |

RoBERTa+LoRA's gains are concentrated in intents that share vocabulary but differ in
phrasing/context (e.g. `contactless_not_working`, `transfer_not_received_by_recipient`,
`extra_charge_on_statement` — all +13 to +21 points of F1), exactly where a bag-of-words
model is expected to struggle. Full per-class comparison, including the (few) intents
where the MLP baseline was already effectively saturated, is in the notebook's
"Compare classification performance" section.

## Repository structure

```
├── app.py                     # Gradio demo (PII redaction + intent classification)
├── notebooks/
│   └── banking_classification_BERT.ipynb   # EDA -> MLP -> LoRA-RoBERTa -> comparison
├── src/
│   ├── data.py                  # data loading + light EDA helpers
│   ├── pii.py                   # PII detection/redaction
│   ├── mlp_model.py             # TF-IDF Dataset + SimpleMLP
│   ├── lora_model.py            # LoRA-adapted RoBERTa builder
│   └── inference.py             # shared redact -> tokenize -> classify pipeline
├── datasets/                   # Banking77 train/test CSVs
├── requirements-dev.txt        # pytest + playwright (UI tests only)
└── tests/
    ├── test_pii.py               # PII redaction unit tests
    └── test_app_ui.py            # Playwright UI tests (renders, redact->classify, dark mode)
```

Trained model artifacts (`models/`) aren't stored in this repo — they're produced
locally by the notebook and published to a Hugging Face Hub model repo instead of being
duplicated in git. See [Model & deployment](#model--deployment).

## Setup

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run the notebook to train both models and save artifacts to `models/` (gitignored).
Then run the demo app:

```bash
python app.py
```

`app.py` uses the local `models/roberta_lora_merged/` if present, otherwise downloads the
published model from the Hugging Face Hub — so it works both right after training and on
a fresh clone/deployment.

## Model & deployment

- **Code + data (this repo):** GitHub.
- **Trained model weights:** published separately to a Hugging Face Hub model repo
  (`mkianih/ai-banking-intent-classifier`), not committed to git.
- **Live demo:** a Hugging Face Space running `app.py`, which downloads the model from
  the Hub repo above at startup.

## PII protection

`src/pii.py` detects and redacts card numbers, CVV/PIN, SSN, IBAN-style account numbers,
emails, phone numbers, addresses, and dates of birth via regex, with optional stable
hashing for low-risk identifiers (email/phone) so repeat mentions stay linkable without
storing the raw value. This runs before any query text reaches the model or gets logged —
see the notebook's "AI best practices: PII protection" section for examples, and
`app.py` for how it's wired into the live demo.

## Key findings

- A TF-IDF + MLP baseline is a strong, fast, cheap classifier here — it gets most intents
  right from surface vocabulary alone.
- Fine-tuning `roberta-base` with LoRA (training ~2% of the model's parameters) improves
  on that baseline by ~3.6 points of accuracy/macro F1, with virtually all of the gain
  concentrated in a specific, identifiable subset of vocabulary-overlapping intents rather
  than spread evenly — a more actionable finding for a real support team than a single
  "transformer wins" headline, since it says exactly where the cheaper baseline is already
  good enough.

See the notebook's "Conclusions and next steps" section for the full write-up.

## Testing

```bash
pip install -r requirements-dev.txt
playwright install chromium
python -m pytest tests/ -v
```

`tests/test_pii.py` covers the redaction regexes directly. `tests/test_app_ui.py` launches
`app.py` and drives it with Playwright — checking the UI renders, that a query containing
PII is redacted before classification and produces a sane prediction, and that the
security-note text stays readable in both light and dark mode (a real contrast bug this
suite caught: Gradio's dark-mode text color washed out static light-mode CSS colors on a
light-green background).

## Next steps

- Confidence-based fallback: route low-confidence predictions to a human agent.
- Investigate confusion pairs for the lowest-F1 intents in both models.
- Calibrate confidence scores if this were ever used for unattended auto-routing.
