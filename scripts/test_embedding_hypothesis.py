#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer


DEFAULT_TEXTS = [
    "Je suis vraiment heureux de voir que tout s'est bien passe.",
    "Elle avait peur de rentrer seule apres la dispute.",
    "Ce message est neutre et decrit simplement une situation.",
    "Il ressentait une grande fierte apres avoir termine son projet.",
    "La remarque l'a mise mal a l'aise devant toute la classe.",
]


@dataclass(frozen=True)
class ModelPaths:
    base: Path
    emotyc1: Path
    emotyc2: Path
    tokenizer: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare all-layer representations of CamemBERT-base, EMOTYC_1 and EMOTYC_2."
    )
    parser.add_argument("--model-root", type=Path, default=Path("models"))
    parser.add_argument("--base-model", type=Path, default=None)
    parser.add_argument("--emotyc1-model", type=Path, default=None)
    parser.add_argument("--emotyc2-model", type=Path, default=None)
    parser.add_argument("--tokenizer", type=Path, default=None)
    parser.add_argument("--texts-file", type=Path, default=None)
    parser.add_argument("--jsonl-text-field", default="text")
    parser.add_argument("--output", type=Path, default=Path("results/report.json"))
    parser.add_argument("--per-sample-output", type=Path, default=None)
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--dtype", default="float32", choices=["float32", "float16"])
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument(
        "--pooling",
        default="mean",
        choices=["mean", "mean_no_special", "cls", "token_flatten"],
        help=(
            "How to turn each layer into a vector before concatenating layers. "
            "token_flatten is the literal layer-token flattening and uses much more memory."
        ),
    )
    parser.add_argument(
        "--layers",
        default="all",
        help="Layer indices to concatenate. Use all, 1-12, or comma/range syntax like 0,6,12.",
    )
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--local-files-only", action="store_true")
    return parser.parse_args()


def resolve_paths(args: argparse.Namespace) -> ModelPaths:
    root = args.model_root
    return ModelPaths(
        base=args.base_model or root / "camembert-base",
        emotyc1=args.emotyc1_model or root / "EMOTYC_1_original",
        emotyc2=args.emotyc2_model or root / "EMOTYC_2_original",
        tokenizer=args.tokenizer or root / "camembert-base",
    )


def read_texts(path: Path | None, text_field: str) -> list[str]:
    if path is None:
        return DEFAULT_TEXTS

    if path.suffix.lower() == ".jsonl":
        texts: list[str] = []
        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                row = json.loads(line)
                value = row.get(text_field)
                if not isinstance(value, str) or not value.strip():
                    raise ValueError(f"Missing non-empty field {text_field!r} at line {line_number}")
                texts.append(value.strip())
        return texts

    with path.open("r", encoding="utf-8") as handle:
        return [line.strip() for line in handle if line.strip()]


def parse_layer_spec(spec: str, num_hidden_state_entries: int) -> list[int]:
    if spec == "all":
        return list(range(num_hidden_state_entries))

    layers: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start_raw, end_raw = part.split("-", 1)
            start = int(start_raw)
            end = int(end_raw)
            if end < start:
                raise ValueError(f"Invalid layer range: {part}")
            layers.update(range(start, end + 1))
        else:
            layers.add(int(part))

    sorted_layers = sorted(layers)
    invalid = [idx for idx in sorted_layers if idx < 0 or idx >= num_hidden_state_entries]
    if invalid:
        raise ValueError(
            f"Invalid layer index {invalid}; model exposes indices 0..{num_hidden_state_entries - 1}"
        )
    return sorted_layers


def choose_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    return torch.device(requested)


def choose_dtype(requested: str, device: torch.device) -> torch.dtype:
    if requested == "float16":
        if device.type != "cuda":
            raise ValueError("float16 is only supported here for CUDA inference.")
        return torch.float16
    return torch.float32


def load_models(paths: ModelPaths, device: torch.device, dtype: torch.dtype, local_files_only: bool):
    base = AutoModel.from_pretrained(
        paths.base,
        local_files_only=local_files_only,
        output_hidden_states=True,
    )
    emotyc1 = AutoModelForSequenceClassification.from_pretrained(
        paths.emotyc1,
        local_files_only=local_files_only,
        output_hidden_states=True,
    )
    emotyc2 = AutoModelForSequenceClassification.from_pretrained(
        paths.emotyc2,
        local_files_only=local_files_only,
        output_hidden_states=True,
    )

    models = {"base": base, "emotyc1": emotyc1, "emotyc2": emotyc2}
    for model in models.values():
        model.eval()
        model.to(device=device, dtype=dtype)
    return models


def load_tokenizer(path: Path, local_files_only: bool):
    return AutoTokenizer.from_pretrained(path, local_files_only=local_files_only, use_fast=True)


def batches(items: list[str], batch_size: int) -> Iterable[list[str]]:
    for start in range(0, len(items), batch_size):
        yield items[start : start + batch_size]


def masked_mean(hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask = mask.to(dtype=hidden.dtype).unsqueeze(-1)
    summed = (hidden * mask).sum(dim=1)
    denom = mask.sum(dim=1).clamp_min(1.0)
    return summed / denom


def representation_from_hidden_states(
    hidden_states: tuple[torch.Tensor, ...],
    attention_mask: torch.Tensor,
    special_tokens_mask: torch.Tensor | None,
    layer_indices: list[int],
    pooling: str,
) -> torch.Tensor:
    vectors: list[torch.Tensor] = []

    if pooling == "mean_no_special":
        if special_tokens_mask is None:
            raise ValueError("mean_no_special requires special_tokens_mask.")
        pooling_mask = attention_mask * (1 - special_tokens_mask)
    else:
        pooling_mask = attention_mask

    for layer_idx in layer_indices:
        hidden = hidden_states[layer_idx]
        if pooling == "cls":
            vectors.append(hidden[:, 0, :])
        elif pooling in {"mean", "mean_no_special"}:
            vectors.append(masked_mean(hidden, pooling_mask))
        elif pooling == "token_flatten":
            mask = attention_mask.to(dtype=hidden.dtype).unsqueeze(-1)
            vectors.append((hidden * mask).reshape(hidden.shape[0], -1))
        else:
            raise ValueError(f"Unsupported pooling: {pooling}")

    return torch.cat(vectors, dim=-1).float()


@torch.inference_mode()
def encode_batch(
    model,
    inputs: dict[str, torch.Tensor],
    layer_indices: list[int],
    pooling: str,
) -> torch.Tensor:
    model_inputs = {
        key: value
        for key, value in inputs.items()
        if key in {"input_ids", "attention_mask", "token_type_ids"}
    }
    outputs = model(**model_inputs, output_hidden_states=True, return_dict=True)
    special_tokens_mask = inputs.get("special_tokens_mask")
    reps = representation_from_hidden_states(
        outputs.hidden_states,
        inputs["attention_mask"],
        special_tokens_mask,
        layer_indices,
        pooling,
    )
    del outputs
    return reps


def pairwise_distances(reference: torch.Tensor, candidate: torch.Tensor) -> dict[str, np.ndarray]:
    cosine = 1.0 - F.cosine_similarity(reference, candidate, dim=-1)
    rmse = torch.sqrt(torch.mean((reference - candidate) ** 2, dim=-1))
    return {
        "cosine_distance": cosine.detach().cpu().numpy(),
        "rmse": rmse.detach().cpu().numpy(),
    }


def bootstrap_ci(values: np.ndarray, samples: int, rng: np.random.Generator) -> list[float]:
    if samples <= 0:
        return []
    n = values.shape[0]
    means = np.empty(samples, dtype=np.float64)
    for idx in range(samples):
        sample_indices = rng.integers(0, n, size=n)
        means[idx] = float(values[sample_indices].mean())
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def summarize_metric(
    emotyc1_values: np.ndarray,
    emotyc2_values: np.ndarray,
    bootstrap_samples: int,
    rng: np.random.Generator,
) -> dict[str, float | list[float] | bool]:
    diff = emotyc2_values - emotyc1_values
    return {
        "base_to_emotyc1_mean": float(emotyc1_values.mean()),
        "base_to_emotyc1_median": float(np.median(emotyc1_values)),
        "base_to_emotyc1_std": float(emotyc1_values.std(ddof=1)) if len(emotyc1_values) > 1 else 0.0,
        "base_to_emotyc2_mean": float(emotyc2_values.mean()),
        "base_to_emotyc2_median": float(np.median(emotyc2_values)),
        "base_to_emotyc2_std": float(emotyc2_values.std(ddof=1)) if len(emotyc2_values) > 1 else 0.0,
        "mean_diff_emotyc2_minus_emotyc1": float(diff.mean()),
        "median_diff_emotyc2_minus_emotyc1": float(np.median(diff)),
        "proportion_texts_supporting_p": float(np.mean(diff > 0)),
        "bootstrap_95ci_mean_diff": bootstrap_ci(diff, bootstrap_samples, rng),
        "supports_p_by_mean": bool(diff.mean() > 0),
    }


def write_per_sample_csv(
    path: Path,
    texts: list[str],
    distances_1: dict[str, np.ndarray],
    distances_2: dict[str, np.ndarray],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    metric_names = sorted(distances_1.keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        header = ["index", "text"]
        for metric in metric_names:
            header.extend(
                [
                    f"{metric}_base_to_emotyc1",
                    f"{metric}_base_to_emotyc2",
                    f"{metric}_diff_emotyc2_minus_emotyc1",
                ]
            )
        writer.writerow(header)

        for idx, text in enumerate(texts):
            row: list[object] = [idx, text]
            for metric in metric_names:
                d1 = float(distances_1[metric][idx])
                d2 = float(distances_2[metric][idx])
                row.extend([d1, d2, d2 - d1])
            writer.writerow(row)


def estimate_hidden_state_gib(batch_size: int, max_length: int, dtype: torch.dtype, layers: int = 13) -> float:
    bytes_per_value = 2 if dtype == torch.float16 else 4
    total = layers * batch_size * max_length * 768 * bytes_per_value
    return total / (1024**3)


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    paths = resolve_paths(args)
    texts = read_texts(args.texts_file, args.jsonl_text_field)
    if not texts:
        raise ValueError("No texts to process.")

    device = choose_device(args.device)
    dtype = choose_dtype(args.dtype, device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False

    print(f"Device: {device}")
    print(f"Dtype: {dtype}")
    print(f"Texts: {len(texts)}")
    print(
        "Approx hidden-state memory for one model/batch before pooling: "
        f"{estimate_hidden_state_gib(args.batch_size, args.max_length, dtype):.2f} GiB"
    )

    tokenizer = load_tokenizer(paths.tokenizer, args.local_files_only)
    models = load_models(paths, device, dtype, args.local_files_only)

    probe = tokenizer(
        texts[:1],
        truncation=True,
        padding=True,
        max_length=args.max_length,
        return_tensors="pt",
    ).to(device)
    with torch.inference_mode():
        probe_outputs = models["base"](**probe, output_hidden_states=True, return_dict=True)
    layer_indices = parse_layer_spec(args.layers, len(probe_outputs.hidden_states))
    del probe_outputs, probe
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print(f"Layer indices: {layer_indices}")
    print(f"Pooling: {args.pooling}")

    all_base_to_emotyc1: dict[str, list[np.ndarray]] = {"cosine_distance": [], "rmse": []}
    all_base_to_emotyc2: dict[str, list[np.ndarray]] = {"cosine_distance": [], "rmse": []}

    processed_texts: list[str] = []
    progress = tqdm(batches(texts, args.batch_size), total=math.ceil(len(texts) / args.batch_size))

    for text_batch in progress:
        tokenized = tokenizer(
            text_batch,
            truncation=True,
            padding="max_length",
            max_length=args.max_length,
            return_tensors="pt",
            return_special_tokens_mask=args.pooling == "mean_no_special",
        )
        tokenized = {key: value.to(device) for key, value in tokenized.items()}

        base_rep = encode_batch(models["base"], tokenized, layer_indices, args.pooling)
        emotyc1_rep = encode_batch(models["emotyc1"], tokenized, layer_indices, args.pooling)
        distances_1 = pairwise_distances(base_rep, emotyc1_rep)
        del emotyc1_rep

        emotyc2_rep = encode_batch(models["emotyc2"], tokenized, layer_indices, args.pooling)
        distances_2 = pairwise_distances(base_rep, emotyc2_rep)
        del base_rep, emotyc2_rep, tokenized

        for metric_name in all_base_to_emotyc1:
            all_base_to_emotyc1[metric_name].append(distances_1[metric_name])
            all_base_to_emotyc2[metric_name].append(distances_2[metric_name])

        processed_texts.extend(text_batch)
        if device.type == "cuda":
            torch.cuda.empty_cache()

    base_to_emotyc1 = {
        metric_name: np.concatenate(values, axis=0)
        for metric_name, values in all_base_to_emotyc1.items()
    }
    base_to_emotyc2 = {
        metric_name: np.concatenate(values, axis=0)
        for metric_name, values in all_base_to_emotyc2.items()
    }

    rng = np.random.default_rng(args.seed)
    metrics = {
        metric_name: summarize_metric(
            base_to_emotyc1[metric_name],
            base_to_emotyc2[metric_name],
            args.bootstrap_samples,
            rng,
        )
        for metric_name in sorted(base_to_emotyc1.keys())
    }

    report = {
        "hypothesis": (
            "P is supported when distances from CamemBERT-base to EMOTYC_1 are lower "
            "than distances from CamemBERT-base to EMOTYC_2."
        ),
        "settings": {
            "device": str(device),
            "dtype": str(dtype),
            "batch_size": args.batch_size,
            "max_length": args.max_length,
            "pooling": args.pooling,
            "layers": layer_indices,
            "bootstrap_samples": args.bootstrap_samples,
            "seed": args.seed,
        },
        "models": {
            "base": str(paths.base),
            "emotyc1": str(paths.emotyc1),
            "emotyc2": str(paths.emotyc2),
            "tokenizer": str(paths.tokenizer),
        },
        "n_texts": len(processed_texts),
        "metrics": metrics,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if args.per_sample_output is not None:
        write_per_sample_csv(args.per_sample_output, processed_texts, base_to_emotyc1, base_to_emotyc2)

    print(json.dumps(report["metrics"], ensure_ascii=False, indent=2))
    print(f"Wrote report: {args.output}")
    if args.per_sample_output is not None:
        print(f"Wrote per-sample distances: {args.per_sample_output}")


if __name__ == "__main__":
    main()

