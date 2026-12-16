"""Run untuned Qwen zero-shot and few-shot baselines on the shared test subset."""

from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import time
from typing import Any

import pandas as pd
import yaml

from src.evaluate import ROOT, evaluate_predictions, load_eval_subset
from src.prompts import build_few_shot_messages, build_messages


def _write_status(run_name: str, reason: str) -> None:
    status = {
        "run_name": run_name,
        "status": "blocked",
        "reason": reason,
        "metrics": None,
    }
    results_dir = ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / f"{run_name}_status.json").write_text(
        json.dumps(status, indent=2), encoding="utf-8"
    )
    print(json.dumps(status, indent=2))


def _predict(
    model_path: str,
    run_name: str,
    few_shot_count: int,
    subset_size: int,
    seed: int,
    adapter_path: str | None = None,
) -> None:
    if importlib.util.find_spec("torch") is None:
        _write_status(run_name, "PyTorch is not installed in this environment.")
        return
    import torch

    if not torch.cuda.is_available():
        _write_status(
            run_name,
            "No CUDA GPU is available. The base model needs a supported GPU for this "
            "script; CPU inference is not attempted on this 7.7-GB machine.",
        )
        return
    if importlib.util.find_spec("transformers") is None:
        _write_status(run_name, "Transformers is not installed in this environment.")
        return

    from transformers import AutoModelForCausalLM, AutoTokenizer

    eval_config = yaml.safe_load((ROOT / "configs/eval.yaml").read_text(encoding="utf-8"))
    train = pd.read_csv(ROOT / "data/processed/train.csv", keep_default_na=False)
    test = load_eval_subset(ROOT / "data/processed/test.csv", subset_size, seed)
    categories = sorted(train["category"].astype(str).unique().tolist())
    demos = (
        train.sample(n=min(few_shot_count, len(train)), random_state=seed)
        .to_dict(orient="records")
        if few_shot_count
        else []
    )
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    tokenizer.truncation_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.float16,
        device_map="auto",
    )
    if adapter_path:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()

    predictions: list[dict[str, Any]] = []
    for row in test.to_dict(orient="records"):
        messages = (
            build_few_shot_messages(row["text"], demos, categories)
            if demos
            else build_messages(row["text"], categories)
        )
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=512,
        ).to(model.device)
        start = time.perf_counter()
        with torch.inference_mode():
            generated = model.generate(
                **inputs,
                max_new_tokens=int(eval_config["max_new_tokens"]),
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        elapsed = time.perf_counter() - start
        raw_output = tokenizer.decode(
            generated[0, inputs["input_ids"].shape[1] :],
            skip_special_tokens=True,
        )
        predictions.append(
            {
                "row_id": row["row_id"],
                "raw_output": raw_output,
                "latency_seconds": elapsed,
            }
        )

    results_dir = ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    prediction_dir = results_dir / "predictions"
    prediction_dir.mkdir(exist_ok=True)
    (prediction_dir / f"{run_name}.jsonl").write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in predictions),
        encoding="utf-8",
    )
    evaluate_predictions(
        test,
        predictions,
        categories,
        results_dir,
        run_name,
        model_path,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--subset-size", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--few-shot-examples", type=int, default=5)
    parser.add_argument("--adapter")
    parser.add_argument("--run-name")
    args = parser.parse_args()
    if not shutil.which("nvidia-smi") and importlib.util.find_spec("torch") is None:
        _write_status(
            "base_zero_shot",
            "No NVIDIA GPU was detected and PyTorch is not installed; inference was not run.",
        )
        _write_status(
            "base_few_shot",
            "No NVIDIA GPU was detected and PyTorch is not installed; inference was not run.",
        )
        return
    if args.adapter or args.run_name:
        _predict(
            args.model,
            args.run_name or "finetuned",
            0 if args.adapter else args.few_shot_examples,
            args.subset_size,
            args.seed,
            args.adapter,
        )
    else:
        _predict(args.model, "base_zero_shot", 0, args.subset_size, args.seed)
        _predict(
            args.model,
            "base_few_shot",
            args.few_shot_examples,
            args.subset_size,
            args.seed,
        )


if __name__ == "__main__":
    main()

