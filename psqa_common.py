#!/usr/bin/env python3
"""
Shared foundations for Assignment-1-PS22: configuration, text matching, caching,
the Ollama client and plotting style. Everything here is used by two or more developers.
"""
# %% [common] Environment, configuration and helpers
import os

# Must be set before transformers is imported. The VDI image ships TensorFlow + Keras 3, and
# transformers will otherwise try to load them and can crash although we only use PyTorch.
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")          # CPU-only by design

import hashlib
import json
import re
import string
import sys
import textwrap
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import requests

# %% [module-only]
from newsqa_loader import load_stratified_newsqa


# %% [common] Configuration (every value can be overridden by an environment variable)
def _env(name: str, default: Any) -> Any:
    raw = os.environ.get(name)
    return default if raw is None or raw == "" else type(default)(raw)


@dataclass
class Config:
    # Data
    newsqa_json: str = field(default_factory=lambda: _env("NEWSQA_JSON", "combined-newsqa-data-v1.json"))
    artifacts: str = field(default_factory=lambda: _env("ARTIFACTS_DIR", "artifacts"))
    sample_size: int = field(default_factory=lambda: _env("SAMPLE_SIZE", 100))
    calib_size: int = field(default_factory=lambda: _env("CALIB_SIZE", 80))
    unanswerable_ratio: float = 0.25
    seed: int = 42
    # Pipeline A
    qa_model: str = field(default_factory=lambda: _env("QA_MODEL", "deepset/roberta-base-squad2"))
    max_length: int = 384
    doc_stride: int = 128
    max_answer_tokens: int = 30
    top_k: int = 10
    match_f1: float = 0.5                     # token-F1 needed for a candidate to count as correct
    # Pipeline B
    embed_model: str = field(default_factory=lambda: _env("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2"))
    chunk_tokens: int = field(default_factory=lambda: _env("CHUNK_TOKENS", 120))
    chunk_overlap: int = field(default_factory=lambda: _env("CHUNK_OVERLAP", 30))
    retrieve_k: int = field(default_factory=lambda: _env("RETRIEVE_K", 4))
    retrieval_scope: str = field(default_factory=lambda: _env("RETRIEVAL_SCOPE", "article"))
    ollama_host: str = field(default_factory=lambda: _env("OLLAMA_HOST", "http://127.0.0.1:11434"))
    ollama_model: str = field(default_factory=lambda: _env("OLLAMA_MODEL", "llama3.1:8b"))
    ollama_fallback: str = field(default_factory=lambda: _env("OLLAMA_FALLBACK_MODEL", "llama3.2:3b"))
    judge_model: str = field(default_factory=lambda: _env("JUDGE_MODEL", ""))   # "" = same as generator
    # Runtime
    threads: int = field(default_factory=lambda: _env("TORCH_THREADS", min(16, os.cpu_count() or 8)))

    def path(self, name: str) -> Path:
        p = Path(self.artifacts)
        p.mkdir(parents=True, exist_ok=True)
        return p / name


# %% [common] Text normalisation and answer matching (SQuAD conventions)
NO_ANSWER = "<NO_ANSWER>"


def normalize_answer(text: str) -> str:
    """Lower-case, drop punctuation and articles, squeeze whitespace."""
    text = "".join(ch for ch in text.lower() if ch not in set(string.punctuation + "“”‘’–—"))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def exact_match(pred: str, gold: str) -> float:
    return float(normalize_answer(pred) == normalize_answer(gold))


def token_f1(pred: str, gold: str) -> float:
    """Harmonic mean of token precision and token recall after normalisation."""
    p, g = normalize_answer(pred).split(), normalize_answer(gold).split()
    if not p or not g:
        return float(p == g)
    common = sum((Counter(p) & Counter(g)).values())
    return 0.0 if common == 0 else 2 * common / (len(p) + len(g))


def best_over_golds(metric: Callable[[str, str], float], pred: str, golds: Iterable[str]) -> float:
    return max((metric(pred, g) for g in golds), default=0.0)


def gold_texts(example: Dict[str, Any], consensus_only: bool = False) -> List[str]:
    if example["is_unanswerable"]:
        return []
    if consensus_only:
        return [example["consensus_answer"]["text"]]
    return [a["text"] for a in example["all_valid_answers"]] or [example["consensus_answer"]["text"]]


def bootstrap_ci(values: Sequence[float], n_boot: int = 2000, seed: int = 42) -> Tuple[float, float, float]:
    """Mean with a 95% percentile-bootstrap interval. Our samples are small, so always report it."""
    v = np.asarray(list(values), dtype=float)
    if v.size == 0:
        return float("nan"), float("nan"), float("nan")
    means = v[np.random.default_rng(seed).integers(0, v.size, (n_boot, v.size))].mean(axis=1)
    return float(v.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def fmt_ci(values: Sequence[float]) -> str:
    m, lo, hi = bootstrap_ci(values)
    return "n/a (no cases)" if np.isnan(m) else f"{m:.3f} [{lo:.3f}, {hi:.3f}]"


# %% [common] Files, checkpoints and dataset access
def fingerprint(*parts: Any) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:16]


def save_json(obj: Any, path: Path) -> None:
    """Write via a temporary file so an interrupted run never leaves a half-written artifact."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)
    print(f"[saved] {path}")


def load_json(path: Path, made_by: str = "") -> Any:
    path = Path(path)
    if not path.exists():
        hint = f" Run {made_by} first." if made_by else ""
        raise FileNotFoundError(f"Missing input artifact: {path.resolve()}.{hint}")
    return json.loads(path.read_text(encoding="utf-8"))


class JsonlCache:
    """Append-only checkpoint. The key covers inputs AND settings, so changing a model,
    prompt or chunk size recomputes, while a plain re-run costs nothing."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.data: Dict[str, Any] = {}
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                try:
                    row = json.loads(line)
                    self.data[row["key"]] = row["value"]
                except (json.JSONDecodeError, KeyError):
                    continue                         # line cut off by an interrupted run

    def get_or_compute(self, key: str, compute: Callable[[], Any]) -> Any:
        if key not in self.data:
            self.data[key] = compute()
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"key": key, "value": self.data[key]}, ensure_ascii=False) + "\n")
        return self.data[key]


def ensure_dataset(cfg: Config, kind: str = "eval") -> Dict[str, Any]:
    """Load the stratified sample, building it only if it is missing or was built with other settings.
    kind='eval'  -> official dev/test splits (all reported numbers)
    kind='calib' -> official train split, used ONLY to fit the no-answer threshold and temperature."""
    name, splits, size = {
        "eval": ("stratified_newsqa_eval.json", ("dev", "test"), cfg.sample_size),
        "calib": ("calibration_newsqa.json", ("train",), cfg.calib_size),
    }[kind]
    path = cfg.path(name)
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        m = data["metadata"]
        if (m.get("requested_sample_size"), m.get("seed"), m.get("unanswerable_ratio")) == (
                size, cfg.seed, cfg.unanswerable_ratio):
            return data
        print(f"[data] {path} was built with different settings; rebuilding.")
    import platform
    cfg.path("made_on.txt").write_text(platform.system(), encoding="utf-8")     # see setup_artifacts_folder()
    return load_stratified_newsqa(cfg.newsqa_json, str(path), splits, size, cfg.unanswerable_ratio, seed=cfg.seed)


def dataset_id(data: Dict[str, Any]) -> str:
    return fingerprint([[e["id"], e["question"]] for e in data["examples"]])


def check_same_dataset(artifact: Dict[str, Any], data: Dict[str, Any], name: str) -> None:
    if artifact["metadata"]["dataset_id"] != dataset_id(data):
        raise RuntimeError(f"{name} was produced from a different evaluation sample. Re-run the developer "
                           "module that creates it, so that all results refer to the same questions.")


# %% [common] Ollama client
class OllamaClient:
    """Small wrapper over Ollama's REST API: health check, model check, retries, JSON-schema output."""

    def __init__(self, host: str, model: str, fallback: str = "", timeout: int = 900):
        self.host = host if host.startswith("http") else f"http://{host}"
        self.timeout = timeout
        self.session = requests.Session()
        self.session.trust_env = False               # never send localhost traffic to a campus proxy
        self.model = self._resolve(model, fallback)

    def _resolve(self, model: str, fallback: str) -> str:
        try:
            r = self.session.get(f"{self.host}/api/tags", timeout=10)
            r.raise_for_status()
        except requests.RequestException as e:
            raise ConnectionError(
                f"Cannot reach Ollama at {self.host} ({type(e).__name__}). Start it in another terminal with "
                "'ollama serve', then re-run. Finished answers are checkpointed and will not be repeated.") from e
        installed = {m["name"] for m in r.json().get("models", [])}
        for wanted in (model, fallback):
            if wanted and (wanted in installed or f"{wanted}:latest" in installed):
                if wanted != model:
                    print(f"[ollama] WARNING: '{model}' is not installed; using fallback '{wanted}'. "
                          "Say so in the report.")
                return wanted
        raise RuntimeError(f"Model '{model}' is not installed. Run:  ollama pull {model}\n"
                           f"Installed: {sorted(installed) or 'none'}")

    def chat(self, system: str, user: str, max_tokens: int = 128, schema: Optional[dict] = None,
             seed: int = 42) -> Dict[str, Any]:
        body: Dict[str, Any] = {
            "model": self.model, "stream": False, "keep_alive": "30m",
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "options": {"temperature": 0.0, "seed": seed, "num_ctx": 4096, "num_predict": max_tokens},
        }
        if schema is not None:
            body["format"] = schema
        error: Optional[Exception] = None
        for attempt in range(3):
            try:
                t0 = time.time()
                r = self.session.post(f"{self.host}/api/chat", json=body, timeout=self.timeout)
                r.raise_for_status()
                d = r.json()
                return {"text": d["message"]["content"].strip(), "seconds": round(time.time() - t0, 2),
                        "prompt_tokens": d.get("prompt_eval_count", 0), "output_tokens": d.get("eval_count", 0)}
            except (requests.RequestException, KeyError, ValueError) as e:
                error = e
                print(f"[ollama] attempt {attempt + 1}/3 failed: {type(e).__name__}: {e}")
                time.sleep(2 * (attempt + 1))
        raise ConnectionError(f"Ollama failed three times: {error}. Progress is checkpointed; "
                              "check 'ollama serve' and re-run to resume.")

    def chat_json(self, system: str, user: str, schema: dict, max_tokens: int = 512) -> Optional[dict]:
        """Schema-constrained call. Returns None (a *judge failure*, never a score) if no valid JSON results."""
        for seed in (42, 43):
            try:
                out = json.loads(self.chat(system, user, max_tokens, schema, seed)["text"])
                if isinstance(out, dict) and all(k in out for k in schema.get("required", [])):
                    return out
            except json.JSONDecodeError:
                pass                                 # usually truncated output: try once more
        return None


# %% [common] Console and plotting helpers
COL = {"blue": "#257de0", "orange": "#f47230", "aqua": "#00b894",
       "ink": "#191919", "muted": "#666666", "grid": "#e6e6e6"}


def banner(title: str) -> None:
    print("\n" + "=" * 96 + f"\n{title}\n" + "=" * 96)


def wrap(text: Any, indent: int = 4, width: int = 92, max_chars: int = 600) -> str:
    s = " ".join(str(text).split())
    s = s if len(s) <= max_chars else s[:max_chars] + " ..."
    return textwrap.fill(s, width, initial_indent=" " * indent, subsequent_indent=" " * indent)


def cell(text: Any, n: int = 70) -> str:
    """Text made safe for one markdown table cell."""
    s = " ".join(str(text).split()).replace("|", "/")
    return s if len(s) <= n else s[: n - 3] + "..."


def get_plt():
    import matplotlib
    if "ipykernel" not in sys.modules:
        matplotlib.use("Agg")                        # works over SSH and in scripts
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.size": 11, "axes.titlesize": 12.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": COL["muted"],
        "axes.labelcolor": COL["ink"], "xtick.color": COL["muted"], "ytick.color": COL["muted"],
        "axes.grid": True, "axes.axisbelow": True, "grid.color": COL["grid"], "grid.linewidth": 0.8,
        "legend.frameon": False, "figure.dpi": 100, "savefig.dpi": 200, "savefig.bbox": "tight"})
    return plt


def finish_figure(fig: Any, path: Path) -> None:
    fig.savefig(path)
    print(f"[saved] {path}")
    if "ipykernel" in sys.modules:
        from IPython.display import display
        display(fig)
    get_plt().close(fig)


def save_markdown(text: str, path: Path) -> None:
    Path(path).write_text(text, encoding="utf-8")
    print(f"[saved] {path}")
    if "ipykernel" in sys.modules:
        from IPython.display import Markdown, display
        display(Markdown(text))


def expect(condition: bool, label: str) -> None:
    """Used by the self-tests; unlike assert it also prints what passed."""
    if not condition:
        raise AssertionError(f"FAILED: {label}")
    print(f"  PASS  {label}")


# %% [module-only]
def run_module(run: Callable[[Config], Any], self_test: Callable[[], None]) -> None:
    """Command line shared by dev1..dev4:  python devN_*.py [--self-test]"""
    if "--self-test" in sys.argv:
        self_test()
        return
    self_test()
    run(Config())
