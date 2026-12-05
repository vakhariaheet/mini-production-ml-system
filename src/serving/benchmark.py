"""Empirical latency / throughput profiling.

Starts the API in a uvicorn subprocess (1 worker, localhost) and fires real
test-window transactions at it over HTTP keep-alive connections. Measures
client-observed latency (includes JSON (de)serialisation, validation and the
network stack) and reports p50/p95/p99.

Scenarios
  A  /predict sequential, primary model                     (headline SLO)
  B  /predict 8 concurrent clients                           (contention)
  B4 /predict 8 concurrent clients, 4 uvicorn worker processes (scale-out)
  C  /predict/batch, 100 records per call                    (throughput)
  D  /predict with primary forced to fail -> fallback path   (degraded mode)
  E  /predict with the single-thread optimisation disabled   (ablation)
  F  In-process predictor, no HTTP                           (decomposition)
  G  Batch CLI on the full test window                       (records/sec)

Run:  python -m src.serving.benchmark --n 1000
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

from src.data_pipeline import ID_COL, PCA_COLS

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "reports"


def load_payloads(n: int) -> list[dict]:
    t = pd.read_parquet(ROOT / "data/splits/test.parquet")
    t = t.sample(n=min(n, len(t)), random_state=0)
    cols = [ID_COL, "Time", "Amount", *PCA_COLS]
    return t[cols].to_dict("records")


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@contextmanager
def server(env_extra: dict | None = None, workers: int = 1):
    port = free_port()
    env = {**os.environ, **(env_extra or {})}
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "src.serving.app:app", "--host", "127.0.0.1",
         "--port", str(port), "--workers", str(workers), "--log-level", "warning", "--no-access-log"],
        cwd=ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    url = f"http://127.0.0.1:{port}"
    try:
        for _ in range(100):
            try:
                if httpx.get(f"{url}/health", timeout=1).status_code in (200, 503):
                    break
            except httpx.HTTPError:
                time.sleep(0.2)
        else:
            raise RuntimeError("server did not start")
        yield url
    finally:
        proc.terminate()
        proc.wait(timeout=10)


def summarize(lat_ms: list[float], wall_s: float, n_records: int, errors: int = 0) -> dict:
    a = np.asarray(lat_ms)
    return {
        "requests": len(a), "errors": errors,
        "p50_ms": round(float(np.percentile(a, 50)), 3),
        "p95_ms": round(float(np.percentile(a, 95)), 3),
        "p99_ms": round(float(np.percentile(a, 99)), 3),
        "mean_ms": round(float(a.mean()), 3),
        "max_ms": round(float(a.max()), 3),
        "requests_per_sec": round(len(a) / wall_s, 1),
        "records_per_sec": round(n_records / wall_s, 1),
    }


def fire_sequential(url: str, payloads: list[dict], warmup: int = 50) -> tuple[dict, list[float]]:
    with httpx.Client(base_url=url, timeout=10) as c:
        for p in payloads[:warmup]:
            c.post("/predict", json=p)
        lat, errors, used = [], 0, set()
        t0 = time.perf_counter()
        for p in payloads:
            s = time.perf_counter()
            r = c.post("/predict", json=p)
            lat.append((time.perf_counter() - s) * 1000)
            if r.status_code != 200:
                errors += 1
            else:
                used.add(r.json()["model_used"])
        wall = time.perf_counter() - t0
    res = summarize(lat, wall, len(payloads), errors)
    res["model_used"] = sorted(used)
    return res, lat


def fire_concurrent(url: str, payloads: list[dict], workers: int = 8) -> dict:
    chunks = [payloads[i::workers] for i in range(workers)]

    def worker(chunk):
        out, err = [], 0
        with httpx.Client(base_url=url, timeout=10) as c:
            c.post("/predict", json=chunk[0])
            for p in chunk:
                s = time.perf_counter()
                r = c.post("/predict", json=p)
                out.append((time.perf_counter() - s) * 1000)
                err += r.status_code != 200
        return out, err

    t0 = time.perf_counter()
    with ThreadPoolExecutor(workers) as ex:
        results = list(ex.map(worker, chunks))
    wall = time.perf_counter() - t0
    lat = [x for r in results for x in r[0]]
    res = summarize(lat, wall, len(payloads), sum(r[1] for r in results))
    res["concurrency"] = workers
    return res


def fire_batch(url: str, payloads: list[dict], batch: int = 100, calls: int = 100) -> dict:
    rng = np.random.default_rng(0)
    with httpx.Client(base_url=url, timeout=30) as c:
        c.post("/predict/batch", json={"transactions": payloads[:batch]})
        lat, err = [], 0
        t0 = time.perf_counter()
        for _ in range(calls):
            idx = rng.choice(len(payloads), batch, replace=False)
            s = time.perf_counter()
            r = c.post("/predict/batch", json={"transactions": [payloads[i] for i in idx]})
            lat.append((time.perf_counter() - s) * 1000)
            err += r.status_code != 200
        wall = time.perf_counter() - t0
    res = summarize(lat, wall, batch * calls, err)
    res["batch_size"] = batch
    return res


def in_process(payloads: list[dict]) -> dict:
    from src.serving.predictor import FraudPredictor
    p = FraudPredictor()
    for x in payloads[:50]:
        p.predict([x])
    lat = []
    t0 = time.perf_counter()
    for x in payloads:
        s = time.perf_counter()
        p.predict([x])
        lat.append((time.perf_counter() - s) * 1000)
    return summarize(lat, time.perf_counter() - t0, len(payloads))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000, help="requests per single-record scenario")
    args = ap.parse_args(argv)
    REPORTS.mkdir(exist_ok=True)
    payloads = load_payloads(args.n)
    results = {"n_requests": args.n, "host": {"platform": sys.platform,
                                                "cpu_count": os.cpu_count(),
                                                "python": sys.version.split()[0]}}

    print("A/B/C: primary model ...")
    with server() as url:
        results["A_single_sequential"], lat_a = fire_sequential(url, payloads)
        results["B_single_concurrent8"] = fire_concurrent(url, payloads, 8)
        results["C_batch100"] = fire_batch(url, payloads)
        results["server_metrics_after_ABC"] = httpx.get(f"{url}/metrics").json()

    print("B4: 4 workers ...")
    with server(workers=4) as url:
        time.sleep(3)  # let all worker processes load the model
        results["B4_concurrent8_4workers"] = fire_concurrent(url, payloads, 8)

    print("D: fallback path (primary forced to fail) ...")
    with server({"FRAUD_CHAOS_PRIMARY_FAIL": "1"}) as url:
        results["D_fallback_sequential"], lat_d = fire_sequential(url, payloads)
        results["D_health"] = httpx.get(f"{url}/health").json()

    print("E: ablation, OpenMP thread pool on for single rows ...")
    with server({"FRAUD_SINGLE_THREAD_SMALL": "0"}) as url:
        results["E_ablation_multithread"], lat_e = fire_sequential(url, payloads)

    print("F: in-process ...")
    results["F_in_process_single"] = in_process(payloads)

    print("G: batch CLI ...")
    from src.serving.predict_batch import run
    results["G_batch_cli"] = run(ROOT / "data/splits/test.parquet", REPORTS / "batch_predictions.csv")

    (REPORTS / "benchmark.json").write_text(json.dumps(results, indent=2))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from src.plot_style import apply as apply_style
    apply_style()
    fig, ax = plt.subplots(figsize=(6.2, 3.2))
    bins = np.linspace(0, np.percentile(lat_e, 99.5), 70)
    for lat, lab, col in ((lat_a, "Gradient boosting (final)", "tab:blue"),
                          (lat_d, "Logistic regression fallback", "tab:orange"),
                          (lat_e, "Gradient boosting, before threading fix", "tab:gray")):
        ax.hist(np.clip(lat, 0, bins[-1]), bins=bins, alpha=0.6, label=lab, color=col)
    ax.set_xlabel("Latency per /predict request (ms)"), ax.set_ylabel("Number of requests")
    ax.set_title("API latency (1000 requests each)")
    ax.legend(fontsize=8)
    fig.tight_layout(), fig.savefig(REPORTS / "figures/latency_hist.png", dpi=200)
    print(json.dumps({k: v for k, v in results.items() if k[0] in "ABCDEFG" and k[1] in "_4"}, indent=2))


if __name__ == "__main__":
    main()
