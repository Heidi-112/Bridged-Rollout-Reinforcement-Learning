#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any


EXPECTED_HF_CONFIG: dict[str, Any] = {
    "model_type": "qwen3",
    "hidden_size": 5120,
    "intermediate_size": 17408,
    "num_hidden_layers": 40,
    "num_attention_heads": 40,
    "num_key_value_heads": 8,
    "vocab_size": 151936,
    "rope_theta": 1_000_000,
    "rms_norm_eps": 1e-6,
    "tie_word_embeddings": False,
}

EXPECTED_MODEL_ARGS: dict[str, int] = {
    "--num-layers": 40,
    "--hidden-size": 5120,
    "--ffn-hidden-size": 17408,
    "--num-attention-heads": 40,
    "--num-query-groups": 8,
    "--vocab-size": 151936,
    "--rotary-base": 1_000_000,
    "--kv-channels": 128,
}

REQUIRED_MODEL_FLAGS = {
    "--group-query-attention",
    "--qk-layernorm",
    "--untie-embeddings-and-output-weights",
}


def load_hf_config(hf_checkpoint: Path) -> dict[str, Any]:
    config_path = hf_checkpoint / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"missing HuggingFace config: {config_path}")
    with config_path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"config.json must contain an object: {config_path}")
    return config


def _same_number(actual: Any, expected: int | float) -> bool:
    try:
        return float(actual) == float(expected)
    except (TypeError, ValueError):
        return False


def validate_qwen3_14b_config(config: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    for key, expected in EXPECTED_HF_CONFIG.items():
        actual = config.get(key)
        matches = _same_number(actual, expected) if isinstance(expected, (int, float)) else actual == expected
        if not matches:
            errors.append(f"config.{key}: expected {expected!r}, got {actual!r}")

    head_dim = config.get("head_dim")
    if head_dim is not None and not _same_number(head_dim, 128):
        errors.append(f"config.head_dim: expected 128 when present, got {head_dim!r}")
    return errors


def validate_hf_weight_index(hf_checkpoint: Path) -> tuple[list[str], dict[str, Any]]:
    errors: list[str] = []
    details: dict[str, Any] = {}
    index_paths = [
        hf_checkpoint / "model.safetensors.index.json",
        hf_checkpoint / "pytorch_model.bin.index.json",
    ]
    index_path = next((path for path in index_paths if path.is_file()), None)

    if index_path is not None:
        try:
            with index_path.open("r", encoding="utf-8") as handle:
                index = json.load(handle)
        except (OSError, json.JSONDecodeError) as exc:
            errors.append(f"failed to read weight index {index_path}: {exc}")
            return errors, details
        weight_map = index.get("weight_map") if isinstance(index, dict) else None
        if not isinstance(weight_map, dict) or not weight_map:
            errors.append(f"weight index has no non-empty weight_map: {index_path}")
            return errors, details
        shard_names = sorted({str(name) for name in weight_map.values()})
        missing = [name for name in shard_names if not (hf_checkpoint / name).is_file()]
        if missing:
            errors.append(f"weight index references {len(missing)} missing shard(s): {missing[:5]}")
        details.update(
            {
                "weight_index": str(index_path),
                "weight_tensor_count": len(weight_map),
                "weight_shard_count": len(shard_names),
            }
        )
        return errors, details

    shards = sorted(hf_checkpoint.glob("*.safetensors")) or sorted(hf_checkpoint.glob("pytorch_model*.bin"))
    if not shards:
        errors.append(f"no HuggingFace weight index or weight shard found under {hf_checkpoint}")
    details["weight_index"] = None
    details["weight_shard_count"] = len(shards)
    return errors, details


def validate_tokenizer_assets(hf_checkpoint: Path) -> tuple[list[str], dict[str, Any]]:
    errors: list[str] = []
    tokenizer_config = hf_checkpoint / "tokenizer_config.json"
    tokenizer_candidates = [
        hf_checkpoint / "tokenizer.json",
        hf_checkpoint / "tokenizer.model",
        hf_checkpoint / "vocab.json",
    ]
    tokenizer_asset = next((path for path in tokenizer_candidates if path.is_file()), None)
    if not tokenizer_config.is_file():
        errors.append(f"missing tokenizer_config.json: {tokenizer_config}")
    if tokenizer_asset is None:
        errors.append(f"missing tokenizer.json/tokenizer.model/vocab.json under {hf_checkpoint}")
    return errors, {
        "tokenizer_config": str(tokenizer_config) if tokenizer_config.is_file() else None,
        "tokenizer_asset": str(tokenizer_asset) if tokenizer_asset else None,
    }


def _model_arg_value(script_text: str, flag: str) -> str | None:
    match = re.search(rf"(?m)^\s*{re.escape(flag)}\s+[\"']?([^\s\"')]+)", script_text)
    return match.group(1) if match else None


def validate_model_args_script(model_args_script: Path) -> tuple[list[str], dict[str, Any]]:
    errors: list[str] = []
    details: dict[str, Any] = {"model_args_script": str(model_args_script)}
    if not model_args_script.is_file():
        return [f"missing model args script: {model_args_script}"], details

    try:
        script_text = model_args_script.read_text(encoding="utf-8")
    except OSError as exc:
        return [f"failed to read model args script {model_args_script}: {exc}"], details
    parsed: dict[str, Any] = {}
    for flag, expected in EXPECTED_MODEL_ARGS.items():
        actual = _model_arg_value(script_text, flag)
        parsed[flag] = actual
        if actual is None or not _same_number(actual, expected):
            errors.append(f"{model_args_script.name} {flag}: expected {expected}, got {actual!r}")
    for flag in sorted(REQUIRED_MODEL_FLAGS):
        if not re.search(rf"(?m)^\s*{re.escape(flag)}(?:\s|$)", script_text):
            errors.append(f"{model_args_script.name}: missing required flag {flag}")
    details["parsed_model_args"] = parsed
    return errors, details


def validate_megatron_checkpoint(ref_load: Path) -> tuple[list[str], dict[str, Any]]:
    errors: list[str] = []
    tracker = ref_load / "latest_checkpointed_iteration.txt"
    release_dir = ref_load / "release"
    tracker_value = None
    if not tracker.is_file():
        errors.append(f"missing Megatron tracker: {tracker}")
    else:
        tracker_value = tracker.read_text(encoding="utf-8").strip()
        if tracker_value != "release":
            errors.append(f"Megatron tracker must contain 'release', got {tracker_value!r}: {tracker}")
    if not release_dir.is_dir():
        errors.append(f"missing Megatron release directory: {release_dir}")
        distcp_files: list[Path] = []
    else:
        distcp_files = list(release_dir.rglob("*.distcp"))
        if not distcp_files:
            errors.append(f"no .distcp files found under {release_dir}")
    return errors, {
        "ref_load": str(ref_load),
        "tracker": tracker_value,
        "distcp_file_count": len(distcp_files),
    }


def validate_assets(
    hf_checkpoint: Path,
    model_args_script: Path,
    ref_load: Path | None = None,
) -> dict[str, Any]:
    errors: list[str] = []
    details: dict[str, Any] = {
        "hf_checkpoint": str(hf_checkpoint),
        "model_args_script": str(model_args_script),
        "ref_load": str(ref_load) if ref_load else None,
    }

    if not hf_checkpoint.is_dir():
        errors.append(f"HuggingFace checkpoint directory not found: {hf_checkpoint}")
    else:
        try:
            config = load_hf_config(hf_checkpoint)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            errors.append(str(exc))
        else:
            errors.extend(validate_qwen3_14b_config(config))
            details["config"] = {key: config.get(key) for key in EXPECTED_HF_CONFIG}
            details["config"]["head_dim"] = config.get("head_dim")
        weight_errors, weight_details = validate_hf_weight_index(hf_checkpoint)
        tokenizer_errors, tokenizer_details = validate_tokenizer_assets(hf_checkpoint)
        errors.extend(weight_errors)
        errors.extend(tokenizer_errors)
        details.update(weight_details)
        details.update(tokenizer_details)

    script_errors, script_details = validate_model_args_script(model_args_script)
    errors.extend(script_errors)
    details.update(script_details)

    if ref_load is not None:
        megatron_errors, megatron_details = validate_megatron_checkpoint(ref_load)
        errors.extend(megatron_errors)
        details.update(megatron_details)

    return {"ok": not errors, "errors": errors, "details": details}


def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser(description="Validate Qwen3-14B HF and Megatron assets for BroRL training")
    parser.add_argument("--hf-checkpoint", type=Path, required=True)
    parser.add_argument(
        "--model-args-script",
        type=Path,
        default=repo_root / "scripts/models/qwen3-14B.sh",
    )
    parser.add_argument("--ref-load", type=Path, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    result = validate_assets(
        hf_checkpoint=args.hf_checkpoint.resolve(),
        model_args_script=args.model_args_script.resolve(),
        ref_load=args.ref_load.resolve() if args.ref_load else None,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["ok"] else 2


if __name__ == "__main__":
    sys.exit(main())
