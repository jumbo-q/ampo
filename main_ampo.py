"""Main training entry for AMPO.

Usage:
    python main_ampo.py
"""

from __future__ import annotations

import ast
import importlib.util
import math
import os
import sys
import textwrap
from pathlib import Path
from typing import Any, Callable

ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import torch
import yaml
from datasets import Dataset, IterableDataset, load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from ampo import AMPOConfig, AMPOTrainer


DEFAULT_CONFIG_PATH = os.environ.get("AMPO_CONFIG", "configs/default.yaml")


def load_config(config_path: str | None = None) -> dict[str, Any]:
    if config_path is None:
        config_path = DEFAULT_CONFIG_PATH
    with open(config_path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def _resolve_torch_dtype(dtype: Any) -> torch.dtype | str | None:
    if dtype is None:
        if torch.cuda.is_available():
            if getattr(torch.cuda, "is_bf16_supported", lambda: False)():
                return torch.bfloat16
            return torch.float16
        return torch.float32
    if isinstance(dtype, torch.dtype):
        return dtype
    if isinstance(dtype, str):
        if dtype == "auto":
            return "auto"
        return getattr(torch, dtype)
    raise ValueError(f"Unsupported torch_dtype value: {dtype!r}")


def _supports_bf16() -> bool:
    return torch.cuda.is_available() and getattr(torch.cuda, "is_bf16_supported", lambda: False)()


def build_training_args(cfg: dict[str, Any]) -> AMPOConfig:
    training_kwargs = dict(cfg.get("training_args", {}))

    if "gradient_accumulation_steps" not in training_kwargs and cfg.get("gradient_accumulation_steps") is not None:
        training_kwargs["gradient_accumulation_steps"] = cfg["gradient_accumulation_steps"]

    if "deepspeed" not in training_kwargs and cfg.get("deepspeed"):
        training_kwargs["deepspeed"] = cfg["deepspeed"]

    if training_kwargs.get("bf16") and not _supports_bf16():
        training_kwargs["bf16"] = False
        training_kwargs.setdefault("fp16", torch.cuda.is_available())

    training_kwargs.setdefault("remove_unused_columns", False)
    training_kwargs.setdefault("report_to", [])

    return AMPOConfig(
        **training_kwargs,
        adaptive_epsilon=cfg.get("adaptive_epsilon", 0.2),
        dataset_num_proc=cfg.get("dataset_num_proc", training_kwargs.get("dataset_num_proc")),
    )


def _infer_file_format(path: str) -> str:
    suffix = Path(path).suffix.lower()
    if suffix in {".json", ".jsonl"}:
        return "json"
    if suffix == ".parquet":
        return "parquet"
    raise ValueError(f"Unsupported file format: {path}")


def _limit_dataset(dataset: Dataset | IterableDataset, max_samples: int | None) -> Dataset | IterableDataset:
    if max_samples is None:
        return dataset
    if isinstance(dataset, Dataset):
        return dataset.select(range(min(len(dataset), max_samples)))
    return dataset.take(max_samples)


def _maybe_parse_text_column(
    dataset: Dataset | IterableDataset,
    num_proc: int | None,
) -> Dataset | IterableDataset:
    if "chosen" in dataset.column_names or "text" not in dataset.column_names:
        return dataset

    def map_fn(example: dict[str, Any]) -> dict[str, Any]:
        text_value = example.get("text")
        if not isinstance(text_value, str):
            return example
        parsed = ast.literal_eval(text_value)
        if isinstance(parsed, dict):
            example.update(parsed)
        return example

    map_kwargs: dict[str, Any] = {}
    if isinstance(dataset, Dataset):
        map_kwargs["num_proc"] = num_proc
        map_kwargs["desc"] = "Parsing structured text column"
    return dataset.map(map_fn, **map_kwargs)


def load_train_dataset(cfg: dict[str, Any], training_args: AMPOConfig) -> Dataset | IterableDataset:
    data_cfg = cfg.get("data", {})
    cache_dir = data_cfg.get("cache_dir")
    max_train_samples = data_cfg.get("max_train_samples")

    if data_cfg.get("dataset_name"):
        dataset = load_dataset(
            path=data_cfg["dataset_name"],
            name=data_cfg.get("dataset_config_name"),
            split=data_cfg.get("train_split", "train"),
            cache_dir=cache_dir,
            data_dir=data_cfg.get("data_dir"),
            data_files=data_cfg.get("data_files"),
            streaming=data_cfg.get("streaming", False),
        )
    else:
        train_files = data_cfg.get("train_files") or data_cfg.get("data_files")
        if not train_files:
            raise ValueError("No training data source found. Set `data.dataset_name` or `data.train_files`.")
        dataset = load_dataset(
            _infer_file_format(train_files[0]),
            data_files=train_files,
            cache_dir=cache_dir,
            split=data_cfg.get("train_split", "train"),
        )

    dataset = _limit_dataset(dataset, max_train_samples)
    dataset = _maybe_parse_text_column(dataset, training_args.dataset_num_proc)
    return dataset


def load_eval_dataset(cfg: dict[str, Any]) -> Dataset | IterableDataset | None:
    eval_cfg = cfg.get("eval_data")
    if not eval_cfg and not cfg.get("eval_data_path"):
        return None

    if eval_cfg:
        eval_cfg = dict(eval_cfg)
        return load_dataset(
            path=eval_cfg["dataset_name"],
            name=eval_cfg.get("dataset_config_name"),
            split=eval_cfg.get("split", "train"),
            cache_dir=cfg.get("data", {}).get("cache_dir"),
            data_dir=eval_cfg.get("data_dir"),
            data_files=eval_cfg.get("data_files"),
            streaming=eval_cfg.get("streaming", False),
        )

    return load_dataset(
        "json",
        data_files=cfg["eval_data_path"],
        cache_dir=cfg.get("data", {}).get("cache_dir"),
        split="train",
    )


def build_custom_loss_fn(cfg: dict[str, Any]) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None:
    custom_loss_cfg = cfg.get("custom_loss")
    if not custom_loss_cfg:
        return None

    if isinstance(custom_loss_cfg, str):
        enabled = True
        source = custom_loss_cfg
        path = None
        function_name = "custom_loss"
    else:
        enabled = custom_loss_cfg.get("enabled", True)
        source = custom_loss_cfg.get("source") or custom_loss_cfg.get("code")
        path = custom_loss_cfg.get("path") or custom_loss_cfg.get("file")
        function_name = custom_loss_cfg.get("function_name", "custom_loss")

    if not enabled:
        return None

    if path:
        loss_path = (ROOT_DIR / path).resolve() if not Path(path).is_absolute() else Path(path).resolve()
        if not loss_path.exists():
            raise FileNotFoundError(f"Custom loss file not found: {loss_path}")

        spec = importlib.util.spec_from_file_location("ampo_custom_loss_module", loss_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Could not load custom loss module from: {loss_path}")

        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        custom_loss_fn = getattr(module, function_name, None)
        if not callable(custom_loss_fn):
            raise ValueError(
                f"Could not find callable `{function_name}` in custom loss file `{loss_path}`."
            )
        return custom_loss_fn

    if not source:
        raise ValueError("`custom_loss` is enabled but no `path` or `source`/`code` was provided.")

    normalized_source = textwrap.dedent(source.replace("\\n", "\n")).strip()
    namespace = {"torch": torch, "F": torch.nn.functional, "math": math}
    exec(compile(normalized_source, "<ampo_custom_loss>", "exec"), namespace, namespace)

    custom_loss_fn = namespace.get(function_name)
    if not callable(custom_loss_fn):
        raise ValueError(
            f"Could not find callable `{function_name}` in custom loss source. "
            "Please define it explicitly."
        )
    return custom_loss_fn


def load_model_and_tokenizer(cfg: dict[str, Any], training_args: AMPOConfig):
    model_cfg = dict(cfg.get("model_args", {}))
    model_name = model_cfg.get("model_name_or_path")
    if not model_name:
        raise ValueError("`model_args.model_name_or_path` must be set.")

    torch_dtype = _resolve_torch_dtype(model_cfg.get("torch_dtype"))
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        trust_remote_code=model_cfg.get("trust_remote_code", True),
        device_map=None,
        torch_dtype=torch_dtype,
        low_cpu_mem_usage=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=model_cfg.get("trust_remote_code", True),
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token or tokenizer.unk_token
    if tokenizer.pad_token_id is not None and getattr(model.config, "pad_token_id", None) is None:
        model.config.pad_token_id = tokenizer.pad_token_id
    if training_args.gradient_checkpointing and hasattr(model.config, "use_cache"):
        model.config.use_cache = False

    return model, tokenizer


def main() -> None:
    os.environ.setdefault("NCCL_TIMEOUT", "72000")

    cfg = load_config()
    training_args = build_training_args(cfg)
    train_dataset = load_train_dataset(cfg, training_args)
    eval_dataset = load_eval_dataset(cfg)
    model, tokenizer = load_model_and_tokenizer(cfg, training_args)
    custom_loss_fn = build_custom_loss_fn(cfg)

    print(f"Using config: {DEFAULT_CONFIG_PATH}")
    print(f"Model loaded: {cfg['model_args']['model_name_or_path']}")
    if hasattr(train_dataset, "column_names"):
        print(f"Train columns: {train_dataset.column_names}")
    if eval_dataset is not None and hasattr(eval_dataset, "column_names"):
        print(f"Eval columns: {eval_dataset.column_names}")

    trainer = AMPOTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        processing_class=tokenizer,
        eval_dataset=eval_dataset,
        custom_loss_fn=custom_loss_fn,
    )

    print("Starting AMPO training...")
    trainer.train()

    print("Saving model...")
    trainer.save_model(training_args.output_dir)
    tokenizer.save_pretrained(training_args.output_dir)
    print("Training completed!")


if __name__ == "__main__":
    main()
