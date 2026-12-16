"""Resumable QLoRA SFT with prompt-masked completion-only loss."""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from src.evaluate import ROOT
from src.prompts import build_messages, format_target


def build_training_text(
    row: dict[str, Any],
    categories: list[str],
    tokenizer: Any,
) -> str:
    """Render one complete chat turn; the collator masks all prompt tokens."""
    messages = build_messages(row["text"], categories)
    messages.append(
        {
            "role": "assistant",
            "content": format_target(row["category"], row.get("priority") or None),
        }
    )
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False,
    )


def _write_status(status: dict[str, Any]) -> None:
    output = ROOT / "results" / "training_status.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(status, indent=2), encoding="utf-8")
    print(json.dumps(status, indent=2))


def _has_cuda_device() -> bool:
    executable = shutil.which("nvidia-smi")
    if not executable:
        return False
    result = subprocess.run(
        [executable, "--query-gpu=name", "--format=csv,noheader"],
        capture_output=True,
        check=False,
        text=True,
        timeout=15,
    )
    return result.returncode == 0 and bool(result.stdout.strip())


class CsvMetricsCallback:
    """Write train/eval log events to a simple append-only CSV."""

    def __new__(cls, output_path: Path):
        from transformers import TrainerCallback

        class _Callback(TrainerCallback):
            def __init__(self) -> None:
                self.output_path = output_path
                self.output_path.parent.mkdir(parents=True, exist_ok=True)
                self.has_header = self.output_path.exists()

            def on_log(self, args, state, control, logs=None, **kwargs):
                if not logs:
                    return control
                row = {
                    "step": state.global_step,
                    "epoch": state.epoch,
                    **logs,
                }
                with self.output_path.open("a", newline="", encoding="utf-8") as file:
                    writer = csv.DictWriter(file, fieldnames=list(row))
                    if not self.has_header:
                        writer.writeheader()
                        self.has_header = True
                    writer.writerow(row)
                return control

        return _Callback()


def train(args: argparse.Namespace) -> None:
    if not _has_cuda_device():
        _write_status(
            {
                "status": "blocked",
                "reason": "QLoRA requires a CUDA GPU; no NVIDIA GPU was detected.",
                "model": None,
                "train_examples": None,
                "eval_examples": None,
                "metrics": None,
            }
        )
        return

    import torch
    from peft import LoraConfig
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        set_seed,
    )
    from transformers.trainer_utils import get_last_checkpoint
    from trl import DataCollatorForCompletionOnlyLM, SFTConfig, SFTTrainer

    config = yaml.safe_load((ROOT / "configs/train.yaml").read_text(encoding="utf-8"))
    training = config["training"]
    seed = int(config["seed"])
    random.seed(seed)
    set_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    model_path = args.model or training["model_name_or_path"]
    output_dir = Path(args.output_dir or training["output_dir"])
    adapter_dir = Path(args.adapter_dir or training["adapter_dir"])
    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir
    if not adapter_dir.is_absolute():
        adapter_dir = ROOT / adapter_dir

    train_frame = pd.read_csv(ROOT / "data/processed/train.csv", keep_default_na=False)
    eval_frame = pd.read_csv(ROOT / "data/processed/validation.csv", keep_default_na=False)
    train_limit = args.max_train_examples or int(training["max_train_examples"])
    if len(train_frame) > train_limit:
        train_frame = train_frame.sample(n=train_limit, random_state=seed)

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    tokenizer.padding_side = "right"
    tokenizer.truncation_side = "left"
    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type=training["quantization"]["quant_type"],
        bnb_4bit_use_double_quant=bool(training["quantization"]["double_quant"]),
        bnb_4bit_compute_dtype=torch.float16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        quantization_config=quant_config,
        torch_dtype=torch.float16,
        device_map={"": 0},
    )
    model.config.use_cache = False

    categories = sorted(train_frame["category"].astype(str).unique().tolist())
    train_rows = train_frame.to_dict(orient="records")
    eval_rows = eval_frame.to_dict(orient="records")
    from datasets import Dataset

    max_length = int(training["max_seq_length"])

    def tokenize_rows(rows: list[dict[str, Any]]) -> Dataset:
        rendered = [build_training_text(row, categories, tokenizer) for row in rows]
        encoded = tokenizer(
            rendered,
            truncation=True,
            max_length=max_length,
            padding=False,
            add_special_tokens=False,
        )
        return Dataset.from_dict(
            {
                "input_ids": encoded["input_ids"],
                "attention_mask": encoded["attention_mask"],
            }
        )

    train_dataset = tokenize_rows(train_rows)
    eval_dataset = tokenize_rows(eval_rows)

    response_marker = tokenizer.encode(
        "<|im_start|>assistant\n",
        add_special_tokens=False,
    )
    if not response_marker:
        raise ValueError("The tokenizer did not encode the assistant response marker.")
    collator = DataCollatorForCompletionOnlyLM(
        response_template=response_marker,
        tokenizer=tokenizer,
    )
    rank = args.lora_rank or int(training["lora_r"])
    lora_config = LoraConfig(
        r=rank,
        lora_alpha=int(training["lora_alpha"]),
        lora_dropout=float(training["lora_dropout"]),
        target_modules="all-linear",
        bias="none",
        task_type="CAUSAL_LM",
    )
    steps = int(training["save_steps"])
    train_args = SFTConfig(
        output_dir=str(output_dir),
        dataset_text_field="text",
        max_seq_length=max_length,
        dataset_kwargs={"skip_prepare_dataset": True},
        packing=False,
        per_device_train_batch_size=int(training["per_device_train_batch_size"]),
        per_device_eval_batch_size=int(training["per_device_eval_batch_size"]),
        gradient_accumulation_steps=int(training["gradient_accumulation_steps"]),
        num_train_epochs=float(args.epochs or training["num_train_epochs"]),
        learning_rate=float(training["learning_rate"]),
        lr_scheduler_type=training["lr_scheduler_type"],
        warmup_ratio=float(training["warmup_ratio"]),
        fp16=True,
        bf16=False,
        gradient_checkpointing=bool(training["gradient_checkpointing"]),
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_dir=str(output_dir / "tensorboard"),
        logging_steps=int(training["logging_steps"]),
        logging_strategy="steps",
        eval_strategy="steps",
        eval_steps=steps,
        save_strategy="steps",
        save_steps=steps,
        save_total_limit=int(training["save_total_limit"]),
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        report_to=["tensorboard"],
        optim="paged_adamw_8bit",
        seed=seed,
        data_seed=seed,
        remove_unused_columns=False,
    )
    trainer = SFTTrainer(
        model=model,
        args=train_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        data_collator=collator,
        peft_config=lora_config,
        callbacks=[CsvMetricsCallback(output_dir / "metrics.csv")],
    )
    checkpoint = args.resume_from_checkpoint
    if checkpoint == "auto":
        checkpoint = get_last_checkpoint(str(output_dir))
    result = trainer.train(resume_from_checkpoint=checkpoint or None)
    trainer.save_model(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    if args.push_to_hub:
        if not os.environ.get("HF_TOKEN"):
            raise ValueError("--push-to-hub requires HF_TOKEN in the environment.")
        if not args.hub_model_id:
            raise ValueError("--push-to-hub requires --hub-model-id.")
        trainer.model.push_to_hub(args.hub_model_id, token=os.environ["HF_TOKEN"])
        tokenizer.push_to_hub(args.hub_model_id, token=os.environ["HF_TOKEN"])
    evaluation = trainer.evaluate()
    _write_status(
        {
            "status": "completed",
            "model": model_path,
            "train_examples": len(train_dataset),
            "eval_examples": len(eval_dataset),
            "best_checkpoint": trainer.state.best_model_checkpoint,
            "train_metrics": result.metrics,
            "eval_metrics": evaluation,
            "adapter_dir": str(adapter_dir),
            "rank": rank,
            "seed": seed,
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model")
    parser.add_argument("--output-dir")
    parser.add_argument("--adapter-dir")
    parser.add_argument("--max-train-examples", type=int)
    parser.add_argument("--lora-rank", type=int)
    parser.add_argument("--epochs", type=float)
    parser.add_argument("--push-to-hub", action="store_true")
    parser.add_argument("--hub-model-id")
    parser.add_argument(
        "--resume-from-checkpoint",
        default="auto",
        help="Checkpoint path, 'auto' for latest, or empty to start from scratch.",
    )
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
