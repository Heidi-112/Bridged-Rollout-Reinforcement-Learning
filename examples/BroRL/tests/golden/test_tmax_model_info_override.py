from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

from slime.utils.types import Sample

from BroRL.terminal_bench_generate import _terminal_bench_rollout_params


REPO_ROOT = Path(__file__).resolve().parents[4]
TB21_SCRIPT_DIR = REPO_ROOT / "examples/BroRL/tb2.1_rl"
if str(TB21_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(TB21_SCRIPT_DIR))

from validate_qwen3_14b_assets import validate_assets  # noqa: E402


def test_runtime_model_override_updates_model_info_name(monkeypatch):
    monkeypatch.setenv("TB2_HARBOR_MODEL", "openai/qwen3-14b")
    monkeypatch.setenv("TB2_MODEL_MAX_INPUT_TOKENS", "39936")
    monkeypatch.setenv("TB2_MODEL_MAX_OUTPUT_TOKENS", "8192")
    sample = Sample(
        index=0,
        group_index=0,
        prompt="solve task",
        metadata={
            "task_id": "task_000001",
            "dataset": "tmax-harbor",
            "model": "openai/qwen3.5-27b",
            "model_info": {
                "name": "openai/qwen3.5-27b",
                "max_input_tokens": 1024,
                "max_output_tokens": 256,
                "input_cost_per_token": 0.0,
                "output_cost_per_token": 0.0,
            },
        },
    )

    params = _terminal_bench_rollout_params(
        SimpleNamespace(rollout_max_turns=40),
        sample,
        {"temperature": 1.0},
    )

    assert params["model"] == "openai/qwen3-14b"
    assert params["model_info"]["name"] == "openai/qwen3-14b"
    assert params["model_info"]["max_input_tokens"] == 39936
    assert params["model_info"]["max_output_tokens"] == 8192
    assert sample.metadata["model_info"]["name"] == "openai/qwen3.5-27b"


def _write_valid_hf_assets(path: Path) -> None:
    config = {
        "model_type": "qwen3",
        "hidden_size": 5120,
        "intermediate_size": 17408,
        "num_hidden_layers": 40,
        "num_attention_heads": 40,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "vocab_size": 151936,
        "rope_theta": 1_000_000,
        "rms_norm_eps": 1e-6,
        "tie_word_embeddings": False,
    }
    path.mkdir()
    (path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (path / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    (path / "tokenizer.json").write_text("{}", encoding="utf-8")
    (path / "model-00001-of-00001.safetensors").write_bytes(b"test")
    (path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"model.embed_tokens.weight": "model-00001-of-00001.safetensors"}}),
        encoding="utf-8",
    )


def test_qwen3_14b_asset_validator_accepts_matching_config(tmp_path):
    hf_checkpoint = tmp_path / "Qwen3-14B"
    _write_valid_hf_assets(hf_checkpoint)

    result = validate_assets(
        hf_checkpoint=hf_checkpoint,
        model_args_script=REPO_ROOT / "scripts/models/qwen3-14B.sh",
    )

    assert result["ok"] is True
    assert result["errors"] == []


def test_qwen3_14b_asset_validator_rejects_wrong_architecture(tmp_path):
    hf_checkpoint = tmp_path / "Qwen3-14B"
    _write_valid_hf_assets(hf_checkpoint)
    config_path = hf_checkpoint / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["num_hidden_layers"] = 32
    config["vocab_size"] = 1000
    config_path.write_text(json.dumps(config), encoding="utf-8")

    result = validate_assets(
        hf_checkpoint=hf_checkpoint,
        model_args_script=REPO_ROOT / "scripts/models/qwen3-14B.sh",
    )

    assert result["ok"] is False
    assert any("config.num_hidden_layers" in error for error in result["errors"])
    assert any("config.vocab_size" in error for error in result["errors"])


def test_qwen3_14b_asset_validator_rejects_missing_weight_shard(tmp_path):
    hf_checkpoint = tmp_path / "Qwen3-14B"
    _write_valid_hf_assets(hf_checkpoint)
    (hf_checkpoint / "model-00001-of-00001.safetensors").unlink()

    result = validate_assets(
        hf_checkpoint=hf_checkpoint,
        model_args_script=REPO_ROOT / "scripts/models/qwen3-14B.sh",
    )

    assert result["ok"] is False
    assert any("missing shard" in error for error in result["errors"])


def test_qwen3_14b_asset_validator_accepts_release_checkpoint(tmp_path):
    hf_checkpoint = tmp_path / "Qwen3-14B"
    _write_valid_hf_assets(hf_checkpoint)
    ref_load = tmp_path / "qwen3-14b-megatron"
    release_dir = ref_load / "release"
    release_dir.mkdir(parents=True)
    (ref_load / "latest_checkpointed_iteration.txt").write_text("release", encoding="utf-8")
    (release_dir / "__0_0.distcp").write_bytes(b"checkpoint")

    result = validate_assets(
        hf_checkpoint=hf_checkpoint,
        model_args_script=REPO_ROOT / "scripts/models/qwen3-14B.sh",
        ref_load=ref_load,
    )

    assert result["ok"] is True
    assert result["details"]["tracker"] == "release"
    assert result["details"]["distcp_file_count"] == 1
