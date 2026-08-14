# Deploying a project to GitHub + Hugging Face Spaces

Quick reference for pushing a repo to GitHub and deploying its Gradio app to a free
Hugging Face Space — the exact steps used for this project.

## Prerequisites
```bash
brew install git-lfs        # for large files (model weights, etc.)
git lfs install
```
- Free accounts on [github.com](https://github.com) and [huggingface.co](https://huggingface.co)
- `gh` (GitHub CLI) and `hf` (Hugging Face CLI) installed

## 1. Prep the repo
- **`.gitignore`** — exclude `.venv/`, caches, and any files not needed to *run* the app
  (e.g. training-only checkpoint artifacts like `optimizer.pt`).
- **`.gitattributes`** — route large files (>10MB, e.g. model weights) through LFS:
  ```
  path/to/model.safetensors filter=lfs diff=lfs merge=lfs -text
  ```
- **`requirements.txt`** — pinned dependency versions.
- **Spaces config** — at the very top of `README.md`:
  ```yaml
  ---
  title: My App
  emoji: 🧟
  colorFrom: green
  colorTo: gray
  sdk: gradio
  sdk_version: 4.44.1
  app_file: app.py
  pinned: false
  ---
  ```

## 2. Commit
```bash
git init
git add .
git commit -m "Initial commit"
```

## 3. Push to GitHub
```bash
gh auth login                          # one-time
gh repo create <repo-name> --public --source=. --remote=origin
git push -u origin main
```

## 4. Push to Hugging Face Spaces
1. Create the Space at huggingface.co/new-space → SDK: **Gradio** → Hardware: **CPU basic (free)**.
2. Log in and push:
   ```bash
   hf auth login                        # paste a write-access token
   git remote add space https://huggingface.co/spaces/<user>/<space-name>
   git push -u space main
   ```
   If the Space already has its own placeholder commit, add `--force` (nothing of value is lost there).

## 5. Verify it's live
```bash
python3 -c "
from huggingface_hub import HfApi
print(HfApi().space_info('<user>/<space-name>').runtime.stage)
"
```
Wait for `RUNNING`, then open `https://huggingface.co/spaces/<user>/<space-name>`.

## Notes
- Double-check the Space's hardware actually landed on **CPU basic** — it can silently
  default to ZeroGPU, which requires wrapping your inference call in `@spaces.GPU` or the
  app won't start.
- Don't list `gradio` itself in `requirements.txt` — the Space provisions it via
  `sdk_version` automatically.
- If a build fails, `stage` alone won't say why — pull the real logs:
  ```bash
  python3 -c "
  import requests
  from huggingface_hub import HfFolder
  r = requests.get('https://huggingface.co/api/spaces/<user>/<space-name>/logs/run',
      headers={'Authorization': f'Bearer {HfFolder.get_token()}'}, stream=True, timeout=15)
  for line in r.iter_lines():
      if line: print(line.decode())
  "
  ```
