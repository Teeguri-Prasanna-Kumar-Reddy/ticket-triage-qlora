"""Benchmark CPU latency and memory for a local GGUF via llama.cpp."""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import subprocess
import time
from pathlib import Path
from typing import Any

import requests
import yaml

from src.evaluate import ROOT, load_eval_subset
from src.prompts import build_messages


def percentile(values: list[float], quantile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * quantile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


def _cpu_model() -> str:
    if platform.system() == "Windows":
        result = subprocess.run(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "(Get-CimInstance Win32_Processor | Select-Object -First 1 -ExpandProperty Name)",
            ],
            capture_output=True,
            check=False,
            text=True,
            timeout=10,
        )
        if result.returncode == 0 and result.stdout.strip():
            return result.stdout.strip()
    else:
        cpu_info = Path("/proc/cpuinfo")
        if cpu_info.is_file():
            for line in cpu_info.read_text(encoding="utf-8").splitlines():
                if line.lower().startswith("model name"):
                    return line.split(":", maxsplit=1)[1].strip()
    return platform.processor() or platform.uname().processor or platform.machine()


def _write_csv(row: dict[str, Any], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    print(json.dumps(row, indent=2))


def _process_tree_rss(process_id: int, psutil: Any) -> int:
    process = psutil.Process(process_id)
    processes = [process, *process.children(recursive=True)]
    return sum(
        item.memory_info().rss
        for item in processes
        if item.is_running()
    )


def benchmark(args: argparse.Namespace) -> None:
    model_path = Path(args.model_path)
    server_binary = Path(args.server_binary) if args.server_binary else None
    row: dict[str, Any] = {
        "status": "blocked",
        "model_path": str(model_path),
        "model_size_bytes": model_path.stat().st_size if model_path.is_file() else None,
        "cpu_model": _cpu_model(),
        "threads": args.threads,
        "iterations": args.iterations,
        "warmup": args.warmup,
        "p50_ms": None,
        "p95_ms": None,
        "throughput_requests_per_second": None,
        "peak_ram_mb": None,
        "reason": None,
    }
    if not model_path.is_file():
        row["reason"] = f"GGUF model file not found: {model_path}"
        _write_csv(row, args.output)
        return
    if server_binary is None or not server_binary.is_file():
        row["reason"] = "Provide --server-binary pointing to a built llama-server."
        _write_csv(row, args.output)
        return

    import psutil

    config = yaml.safe_load((ROOT / "configs/train.yaml").read_text(encoding="utf-8"))
    eval_config = yaml.safe_load((ROOT / "configs/eval.yaml").read_text(encoding="utf-8"))
    example = load_eval_subset(
        ROOT / "data/processed/test.csv",
        1,
        int(eval_config["seed"]),
    ).iloc[0]
    request_payload = {
        "model": "local-gguf",
        "messages": build_messages(
            str(example["text"]),
            config["dataset"]["active_categories"],
        ),
        "temperature": 0,
        "max_tokens": int(eval_config["max_new_tokens"]),
    }
    port = args.port
    log_path = ROOT / "results" / "benchmark-llama-server.log"
    with log_path.open("w", encoding="utf-8") as log_file:
        process = subprocess.Popen(
            [
                str(server_binary),
                "-m",
                str(model_path.resolve()),
                "-c",
                "512",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--threads",
                str(args.threads),
            ],
            stdout=log_file,
            stderr=subprocess.STDOUT,
        )
        try:
            base_url = f"http://127.0.0.1:{port}"
            deadline = time.monotonic() + 120
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    raise RuntimeError(
                        f"llama-server exited with code {process.returncode}; see {log_path}."
                    )
                try:
                    health = requests.get(f"{base_url}/health", timeout=2)
                    if health.ok:
                        break
                except requests.RequestException:
                    time.sleep(1)
            else:
                raise TimeoutError("llama-server did not become healthy within 120 seconds.")

            for _ in range(args.warmup):
                response = requests.post(
                    f"{base_url}/v1/chat/completions",
                    json=request_payload,
                    timeout=args.timeout,
                )
                response.raise_for_status()

            latencies: list[float] = []
            peak_rss = 0
            all_started = time.perf_counter()
            for _ in range(args.iterations):
                started = time.perf_counter()
                response = requests.post(
                    f"{base_url}/v1/chat/completions",
                    json=request_payload,
                    timeout=args.timeout,
                )
                response.raise_for_status()
                latencies.append(time.perf_counter() - started)
                peak_rss = max(peak_rss, _process_tree_rss(process.pid, psutil))
            total_elapsed = time.perf_counter() - all_started
            row.update(
                {
                    "status": "completed",
                    "p50_ms": percentile(latencies, 0.50) * 1000,
                    "p95_ms": percentile(latencies, 0.95) * 1000,
                    "throughput_requests_per_second": (
                        args.iterations / total_elapsed if total_elapsed else None
                    ),
                    "peak_ram_mb": peak_rss / (1024**2),
                    "reason": None,
                }
            )
        finally:
            process.terminate()
            try:
                process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
    _write_csv(row, args.output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-path",
        default=str(ROOT / "models/finetuned-q4_k_m.gguf"),
    )
    parser.add_argument("--server-binary")
    parser.add_argument("--threads", type=int, default=max(1, os.cpu_count() or 1))
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--port", type=int, default=18082)
    parser.add_argument("--output", type=Path, default=ROOT / "results/latency.csv")
    args = parser.parse_args()
    if args.iterations < 1 or args.warmup < 0 or args.threads < 1:
        parser.error("iterations/threads must be positive and warmup must be non-negative.")
    benchmark(args)


if __name__ == "__main__":
    main()
