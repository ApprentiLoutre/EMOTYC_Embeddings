#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

PYTHON_BIN="${PYTHON_BIN:-python3}"
VENV_DIR="${VENV_DIR:-.venv}"
MODEL_DIR="${MODEL_DIR:-models}"
TEXTS_XLSX_SOURCE="${TEXTS_XLSX_SOURCE:-/workspaces/workspace/Eval-EMOTYC/golds/emotexttokids_gold_flat.xlsx}"
CREATE_VENV="${CREATE_VENV:-1}"
DOWNLOAD_ONNX_REPO="${DOWNLOAD_ONNX_REPO:-1}"

HF_BASE_REPO="${HF_BASE_REPO:-camembert-base}"
HF_EMOTYC1_REPO="${HF_EMOTYC1_REPO:-TextToKids/CamemBERT-base-EmoTextToKids}"
HF_ONNX_REPO="${HF_ONNX_REPO:-GwendalTsang/EMOTYC_2}"

GITLAB_CHECKPOINT_RAW_BASE="${GITLAB_CHECKPOINT_RAW_BASE:-https://gitlab.huma-num.fr/texttokids/ttkwp3-2025/-/raw/main/text_complexity/server/src/resources/modele_emotyc/maisonBinaire_multi_tout_entier_isole_pondere50_9_epochs_3_checkpoint-14676}"

export MODEL_DIR
export DOWNLOAD_ONNX_REPO
export HF_BASE_REPO
export HF_EMOTYC1_REPO
export HF_ONNX_REPO

if [ "$CREATE_VENV" = "1" ]; then
  "$PYTHON_BIN" -m venv "$VENV_DIR"
  # shellcheck disable=SC1091
  source "$VENV_DIR/bin/activate"
else
  PYTHON_BIN="${PYTHON_BIN:-python3}"
fi

python -m pip install --upgrade pip

if ! python -c "import torch" >/dev/null 2>&1; then
  python -m pip install torch
fi

python -m pip install -r requirements.txt

mkdir -p "$MODEL_DIR"

python - <<'PY'
import os
from huggingface_hub import snapshot_download

model_dir = os.environ.get("MODEL_DIR", "models")
token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")

downloads = [
    {
        "repo_id": os.environ.get("HF_BASE_REPO", "camembert-base"),
        "local_dir": os.path.join(model_dir, "camembert-base"),
        "allow_patterns": [
            "config.json",
            "model.safetensors",
            "tokenizer.json",
            "tokenizer_config.json",
            "sentencepiece.bpe.model",
            "special_tokens_map.json",
            "*.txt",
        ],
    },
    {
        "repo_id": os.environ.get("HF_EMOTYC1_REPO", "TextToKids/CamemBERT-base-EmoTextToKids"),
        "local_dir": os.path.join(model_dir, "EMOTYC_1_original"),
        "allow_patterns": [
            "config.json",
            "model.safetensors",
            "tokenizer.json",
            "tokenizer_config.json",
            "sentencepiece.bpe.model",
            "special_tokens_map.json",
            "*.txt",
        ],
    },
]

if os.environ.get("DOWNLOAD_ONNX_REPO", "1") == "1":
    downloads.append(
        {
            "repo_id": os.environ.get("HF_ONNX_REPO", "GwendalTsang/EMOTYC_2"),
            "local_dir": os.path.join(model_dir, "EMOTYC_ONNX_repo"),
            "allow_patterns": [
                "README.md",
                "config.json",
                "tokenizer.json",
                "EMOTYC_1/model.onnx",
                "EMOTYC_2/model.onnx",
            ],
        }
    )

for item in downloads:
    print(f"Downloading {item['repo_id']} -> {item['local_dir']}")
    snapshot_download(
        repo_id=item["repo_id"],
        repo_type="model",
        local_dir=item["local_dir"],
        allow_patterns=item["allow_patterns"],
        token=token,
    )
PY

mkdir -p "$MODEL_DIR/EMOTYC_2_original"

download_gitlab_file() {
  local filename="$1"
  local output="$MODEL_DIR/EMOTYC_2_original/$filename"
  local url="$GITLAB_CHECKPOINT_RAW_BASE/$filename"

  if [ -s "$output" ]; then
    echo "Already present: $output"
    return
  fi

  echo "Downloading $url -> $output"
  curl --fail --location --continue-at - --output "$output" "$url"
}

download_gitlab_file "config.json"
download_gitlab_file "pytorch_model.bin"
download_gitlab_file "trainer_state.json"

mkdir -p data results

if [ -f "$TEXTS_XLSX_SOURCE" ]; then
  python scripts/build_texts_from_xlsx.py \
    --xlsx "$TEXTS_XLSX_SOURCE" \
    --output data/example_texts.txt \
    --column TEXT
elif [ -f data/example_texts.txt ]; then
  echo "Using existing data/example_texts.txt"
else
  echo "No TEXT corpus generated: $TEXTS_XLSX_SOURCE was not found." >&2
  echo "Set TEXTS_XLSX_SOURCE=/path/to/emotexttokids_gold_flat.xlsx and rerun setup.sh." >&2
fi

echo
echo "Setup complete."
echo "Run:"
echo "  source $VENV_DIR/bin/activate"
echo "  python scripts/test_embedding_hypothesis.py --texts-file data/example_texts.txt --device cuda --batch-size 32"
