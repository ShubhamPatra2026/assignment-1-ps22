#!/usr/bin/env python3
"""
Master integration script: runs the four developer modules in order on one shared configuration.

    python run_all.py                 everything (finished work is reused from artifacts/)
    python run_all.py --setup         first install whatever is missing (see setup_env.py), then run everything
    python run_all.py --self-test     only the unit tests; needs no data, model or Ollama
    python run_all.py --check         is this machine ready? (packages, dataset, Ollama, disk)
    python run_all.py --only 2 4      chosen developers only
    python run_all.py --fresh         delete cached model outputs first (human ratings are kept)
"""
import argparse
import importlib.util
import shutil
import time

from setup_env import setup_everything
from psqa_common import Config, OllamaClient, banner, os
from dev1_extractive_qa import run_dev1, self_test_dev1
from dev2_extractive_eval_analysis import run_dev2, self_test_dev2
from dev3_rag_qa_ollama import run_dev3, self_test_dev3
from dev4_generative_eval_synthesis import run_dev4, self_test_dev4

STAGES = {1: ("Extractive QA", run_dev1, self_test_dev1), 2: ("Pipeline A metrics", run_dev2, self_test_dev2),
          3: ("RAG QA", run_dev3, self_test_dev3), 4: ("Judge and synthesis", run_dev4, self_test_dev4)}


def check(cfg: Config) -> bool:
    banner("Environment check")
    ok = True
    for pkg in ("torch", "transformers", "sentence_transformers", "numpy", "pandas", "scipy", "matplotlib", "tqdm", "requests"):
        found = importlib.util.find_spec(pkg) is not None
        ok &= found
        print(f"  {'ok  ' if found else 'MISS'} package {pkg}")
    data = os.path.exists(cfg.newsqa_json) or os.path.exists(os.path.join(cfg.artifacts, "stratified_newsqa_eval.json"))
    print(f"  {'ok  ' if data else 'MISS'} dataset {cfg.newsqa_json}")
    try:
        llm = OllamaClient(cfg.ollama_host, cfg.ollama_model, cfg.ollama_fallback)
        print(f"  ok   Ollama at {llm.host}, model {llm.model}")
    except (ConnectionError, RuntimeError) as e:
        ok = False
        print(f"  MISS Ollama: {e}")
    print(f"  info {os.cpu_count()} CPUs, {cfg.threads} torch threads, {shutil.disk_usage('.').free / 1e9:.0f} GB free disk")
    return ok and data


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--setup", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--only", nargs="+", type=int, choices=list(STAGES), default=list(STAGES))
    args = ap.parse_args()
    if args.setup:
        setup_everything()
    cfg = Config()
    if args.check:
        raise SystemExit(0 if check(cfg) else 1)
    for i in args.only:
        STAGES[i][2]()
    if args.self_test:
        print("\nAll self-tests passed.")
        return
    if args.fresh:
        for f in cfg.path(".").glob("cache_*.jsonl"):
            print(f"[fresh] removing {f}")
            f.unlink()
    times = {}
    for i in args.only:
        t0 = time.time()
        STAGES[i][1](cfg)
        times[i] = time.time() - t0
    banner("RUN COMPLETE")
    for i, t in times.items():
        print(f"  Developer {i}  {STAGES[i][0]:<22}{t / 60:>7.1f} min")
    print(f"  Results are in {os.path.abspath(cfg.artifacts)}")


if __name__ == "__main__":
    main()
