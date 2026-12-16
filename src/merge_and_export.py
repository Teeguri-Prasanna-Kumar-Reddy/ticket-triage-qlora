"""Merge a trained adapter, convert it to GGUF, quantize, and evaluate locally."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import requests
import yaml

from src.evaluate import ROOT, evaluate_predictions, load_eval_subset
from src.prompts import build_messages


def _write_status(status: dict[str, Any]) -> None:
    results_dir = ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "export_status.json").write_text(
        json.dumps(status, indent=2), encoding="utf-8"
    )
    print(json.dumps(status, indent=2))


def _run(command: list[str], cwd: Path | None = None) -> None:
    print("+", subprocess.list2cmdline(command))
    subprocess.run(command, cwd=cwd, check=True)


def _find_quantize_binary(llama_cpp_dir: Path) -> Path:
    candidates = [
        llama_cpp_dir / "build" / "bin" / "llama-quantize",
        llama_cpp_dir / "build" / "bin" / "Release" / "llama-quantize.exe",
        llama_cpp_dir / "llama-quantize",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    binary = shutil.which("llama-quantize")
    if binary:
        return Path(binary)
    raise FileNotFoundError("llama-quantize was not found; build llama.cpp first.")


def _evaluate_gguf(
    model_path: Path, server_binary: Path, output_name: str
) -> dict[str, Any]:
    config = yaml.safe_load((ROOT / "configs/train.yaml").read_text(encoding="utf-8"))
    eval_config = yaml.safe_load((ROOT / "configs/eval.yaml").read_text(encoding="utf-8"))
    categories = config["dataset"]["active_categories"]
    examples = load_eval_subset(
        ROOT / "data/processed/test.csv",
        int(eval_config["test_subset_size"]),
        int(eval_config["seed"]),
    )
    port = 18081
    log_path = ROOT / "results" / "gguf-eval-server.log"
    with log_path.open("w", encoding="utf-8") as log_file:
        process = subprocess.Popen(
            [
                str(server_binary),
                "-m",
                str(model_path),
                "-c",
                "512",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--threads",
                str(max(1, (os.cpu_count() or 2) // 2)),
            ],
            stdout=log_file,
            stderr=subprocess.STDOUT,
        )
        try:
            health_url = f"http://127.0.0.1:{port}/health"
            deadline = time.monotonic() + 120
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    raise RuntimeError(
                        f"llama-server exited with code {process.returncode}; see {log_path}."
                    )
                try:
                    health = requests.get(health_url, timeout=2)
                    if health.ok:
                        break
                except requests.RequestException:
                    time.sleep(1)
            else:
                raise TimeoutError("llama-server did not become healthy within 120 seconds.")

            predictions: list[dict[str, Any]] = []
            for row in examples.to_dict(orient="records"):
                started = time.perf_counter()
                response = requests.post(
                    f"http://127.0.0.1:{port}/v1/chat/completions",
                    json={
                        "model": "local-gguf",
                        "messages": build_messages(row["text"], categories),
                        "temperature": 0,
                        "max_tokens": int(eval_config["max_new_tokens"]),
                    },
                    timeout=float(eval_config["request_timeout_seconds"]),
                )
                response.raise_for_status()
                raw_output = response.json()["choices"][0]["message"]["content"]
                predictions.append(
                    {
                        "row_id": row["row_id"],
                        "raw_output": raw_output,
                        "latency_seconds": time.perf_counter() - started,
                    }
                )
            prediction_dir = ROOT / "results" / "predictions"
            prediction_dir.mkdir(parents=True, exist_ok=True)
            (prediction_dir / f"{output_name}.jsonl").write_text(
                "".join(
                    json.dumps(item, ensure_ascii=False) + "\n"
                    for item in predictions
                ),
                encoding="utf-8",
            )
            metrics = evaluate_predictions(
                examples,
                predictions,
                categories,
                ROOT / "results",
                output_name,
                f"GGUF {model_path.name}",
            )
            return metrics
        finally:
            process.terminate()
            try:
                process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def export(args: argparse.Namespace) -> None:
    adapter_dir = Path(args.adapter_dir)
    if not adapter_dir.is_absolute():
        adapter_dir = ROOT / adapter_dir
    if not adapter_dir.exists():
        _write_status(
            {
                "status": "blocked",
                "reason": f"Adapter directory does not exist: {args.adapter_dir}",
                "metrics": None,
            }
        )
        return

    llama_cpp_value = args.llama_cpp_dir or os.environ.get("LLAMA_CPP_DIR")
    if not llama_cpp_value:
        _write_status(
            {
                "status": "blocked",
                "reason": "Set LLAMA_CPP_DIR to a built llama.cpp checkout.",
                "adapter_dir": str(adapter_dir),
                "metrics": None,
            }
        )
        return
    llama_cpp_dir = Path(llama_cpp_value).resolve()
    if not llama_cpp_dir.is_dir():
        raise FileNotFoundError(f"llama.cpp checkout does not exist: {llama_cpp_dir}")

    import torch
    from peft import AutoPeftModelForCausalLM
    from transformers import AutoTokenizer

    merged_dir = Path(args.merged_dir)
    if not merged_dir.is_absolute():
        merged_dir = ROOT / merged_dir
    merged_dir.mkdir(parents=True, exist_ok=True)
    model = AutoPeftModelForCausalLM.from_pretrained(
        str(adapter_dir),
        torch_dtype=torch.float16,
        device_map="auto",
    )
    merged_model = model.merge_and_unload()
    merged_model.save_pretrained(merged_dir, safe_serialization=True)
    AutoTokenizer.from_pretrained(str(adapter_dir)).save_pretrained(merged_dir)
    del merged_model, model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    eval_config = yaml.safe_load((ROOT / "configs/eval.yaml").read_text(encoding="utf-8"))
    _run(
        [
            sys.executable,
            "-m",
            "src.baselines_local",
            "--model",
            str(merged_dir),
            "--run-name",
            "finetuned_fp16",
            "--subset-size",
            str(eval_config["test_subset_size"]),
        ],
        cwd=ROOT,
    )
    fp16_metrics_path = ROOT / "results/finetuned_fp16.json"
    if not fp16_metrics_path.is_file():
        raise FileNotFoundError("FP16 merged-model evaluation did not produce metrics.")
    fp16_metrics = json.loads(fp16_metrics_path.read_text(encoding="utf-8"))
    merged_size = sum(
        path.stat().st_size for path in merged_dir.rglob("*") if path.is_file()
    )

    convert_script = llama_cpp_dir / "convert_hf_to_gguf.py"
    if not convert_script.is_file():
        raise FileNotFoundError(f"GGUF converter not found at {convert_script}.")
    quantize_binary = _find_quantize_binary(llama_cpp_dir)
    f16_path = Path(args.f16_output)
    q4_path = Path(args.q4_output)
    if not f16_path.is_absolute():
        f16_path = ROOT / f16_path
    if not q4_path.is_absolute():
        q4_path = ROOT / q4_path
    f16_path.parent.mkdir(parents=True, exist_ok=True)
    q4_path.parent.mkdir(parents=True, exist_ok=True)
    _run(
        [
            sys.executable,
            str(convert_script),
            str(merged_dir),
            "--outfile",
            str(f16_path),
            "--outtype",
            "f16",
        ],
        cwd=llama_cpp_dir,
    )
    _run(
        [str(quantize_binary), str(f16_path), str(q4_path), "Q4_K_M"],
        cwd=llama_cpp_dir,
    )
    server_binary = (
        Path(args.server_binary)
        if args.server_binary
        else llama_cpp_dir / "build" / "bin" / "llama-server"
    )
    if not server_binary.is_absolute():
        server_binary = llama_cpp_dir / server_binary
    if not server_binary.exists():
        raise FileNotFoundError(f"llama-server was not found at {server_binary}.")
    quantized_metrics = _evaluate_gguf(
        q4_path, server_binary, "finetuned_gguf_q4_k_m"
    )
    _write_status(
        {
            "status": "completed",
            "merged_model_path": str(merged_dir),
            "fp16_size_bytes": merged_size,
            "fp16_metrics": fp16_metrics,
            "gguf_model_path": str(q4_path),
            "gguf_size_bytes": q4_path.stat().st_size,
            "gguf_metrics": quantized_metrics,
            "quantization_macro_f1_drop": (
                fp16_metrics["macro_f1"] - quantized_metrics["macro_f1"]
            ),
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter-dir", default="models/adapter-best")
    parser.add_argument("--merged-dir", default="models/merged-fp16")
    parser.add_argument("--f16-output", default="models/finetuned-f16.gguf")
    parser.add_argument("--q4-output", default="models/finetuned-q4_k_m.gguf")
    parser.add_argument("--llama-cpp-dir")
    parser.add_argument("--server-binary")
    export(parser.parse_args())


if __name__ == "__main__":
    main()
