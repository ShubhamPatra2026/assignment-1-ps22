#!/usr/bin/env python3
"""
One-step setup. The notebook runs this by itself in its first cell; for the scripts run  python setup_env.py

It finds the dataset, installs missing Python packages into the running Python, installs Ollama in your home
folder (no admin rights), starts the server and downloads the models. Whatever is already there is skipped,
so running it again takes seconds.
"""
# %% [setup] Automatic setup
import importlib
import importlib.metadata as pkg_meta
import json
import os
import platform
import shutil
import site
import subprocess
import sys
import tarfile
import time
import zipfile
from pathlib import Path

SETUP_HOME = Path.home() / ".local" / "share" / "ps22"
DATASET_NAME = "combined-newsqa-data-v1.json"
OLLAMA_URL = "https://ollama.com/download/ollama-linux-amd64.tar.zst"


def _say(step: str, text: str) -> None:
    print(f"[setup] {step:<9} {text}", flush=True)


def _version(dist: str) -> tuple:
    """Installed version as (major, minor); () if the package is missing."""
    try:
        return tuple(int("".join(c for c in p if c.isdigit()) or 0) for p in pkg_meta.version(dist).split("+")[0].split(".")[:2])
    except pkg_meta.PackageNotFoundError:
        return ()


def setup_dataset() -> None:
    """Find the NewsQA file near the notebook or in the usual upload folders, also inside a .zip."""
    wanted = Path(os.environ.get("NEWSQA_JSON") or DATASET_NAME)
    arts = Path(os.environ.get("ARTIFACTS_DIR") or "artifacts")
    if wanted.is_file():
        _say("dataset", f"found {wanted}")
        return
    home, zips = Path.home(), []
    for root in (Path.cwd(), Path.cwd().parent, home / "Downloads", home / "Desktop", home / "Documents", home):
        for folder, dirs, files in os.walk(root):
            depth = len(Path(folder).relative_to(root).parts)
            dirs[:] = [] if depth >= 3 else [d for d in dirs if not d.startswith((".", "anaconda", "miniconda", "AppData"))]
            if DATASET_NAME in files:
                os.environ["NEWSQA_JSON"] = str(Path(folder) / DATASET_NAME)
                _say("dataset", f"found {os.environ['NEWSQA_JSON']}")
                return
            zips += [Path(folder) / f for f in files if f.lower().endswith(".zip") and "newsqa" in f.lower()]
    for z in dict.fromkeys(zips):
        try:
            with zipfile.ZipFile(z) as archive:
                for member in archive.namelist():
                    if Path(member).name == DATASET_NAME:
                        _say("dataset", f"unpacking {z}")
                        with archive.open(member) as src, open(DATASET_NAME + ".part", "wb") as dst:
                            shutil.copyfileobj(src, dst)
                        os.replace(DATASET_NAME + ".part", DATASET_NAME)
                        os.environ["NEWSQA_JSON"] = DATASET_NAME
                        return
        except (zipfile.BadZipFile, OSError):
            continue
    if (arts / "stratified_newsqa_eval.json").exists() and (arts / "calibration_newsqa.json").exists():
        _say("dataset", "original file not found; using the sample already saved in " + str(arts))
        return
    raise FileNotFoundError(f"{DATASET_NAME} was not found. Put it in {Path.cwd()} (next to the notebook) and run this cell again. "
                            "It cannot be downloaded automatically because NewsQA is only available under its own licence.")


def setup_artifacts_folder() -> None:
    """Results copied from another computer must not be shown as results of this one."""
    if os.environ.get("ARTIFACTS_DIR"):
        return
    folder, mark = Path("artifacts"), Path("artifacts") / "made_on.txt"
    used = folder.exists() and any(folder.glob("cache_*.jsonl"))
    if used and (not mark.exists() or mark.read_text(encoding="utf-8").strip() != platform.system()):
        os.environ["ARTIFACTS_DIR"] = f"artifacts_{platform.system().lower()}"
        _say("results", f"'artifacts' holds results from another computer or an older version; using '{os.environ['ARTIFACTS_DIR']}' instead")


def setup_packages() -> None:
    need = []
    torch_v = _version("torch")
    if not torch_v:
        need.append("torch")
    # Newer transformers 4.x releases refuse an old PyTorch; keep the lab's PyTorch and pick a matching version.
    top = "5" if not torch_v or torch_v >= (2, 2) else "4.49"
    tr = _version("transformers")
    if not ((4, 44) <= tr < (5,)) or (top != "5" and tr >= (4, 49)):
        need.append(f"transformers>=4.44,<{top}")
    if not ((3,) <= _version("sentence-transformers") < (6,)):
        need.append("sentence-transformers>=3.0,<6")
    need += [p for p in ("numpy", "pandas", "scipy", "matplotlib", "tqdm", "requests", "zstandard") if not _version(p)]
    if need:
        _say("packages", "installing " + ", ".join(need) + " (a few minutes)")
        cmd = [sys.executable, "-m", "pip", "install", "--disable-pip-version-check", "-q", *need]
        if platform.system() == "Linux" and "torch" in need:
            cmd += ["--extra-index-url", "https://download.pytorch.org/whl/cpu"]
        done = subprocess.run(cmd, capture_output=True, text=True)
        if done.returncode and sys.prefix == sys.base_prefix:
            done = subprocess.run(cmd + ["--user"], capture_output=True, text=True)
        if done.returncode:
            raise RuntimeError("pip could not install the packages. Is there internet access? Last lines:\n" + (done.stderr or done.stdout)[-1500:])
        if site.ENABLE_USER_SITE and site.getusersitepackages() not in sys.path:
            sys.path.insert(0, site.getusersitepackages())       # created just now, so Python has not seen it yet
        importlib.invalidate_caches()
    env = {**os.environ, "USE_TF": "0", "TRANSFORMERS_NO_TF": "1", "CUDA_VISIBLE_DEVICES": ""}
    test = subprocess.run([sys.executable, "-c", "import torch, transformers, sentence_transformers as s; from transformers import "
                           "AutoModelForQuestionAnswering; print('torch', torch.__version__, '| transformers', transformers.__version__, "
                           "'| sentence-transformers', s.__version__)"], capture_output=True, text=True, env=env)
    if test.returncode:
        raise RuntimeError("The packages are installed but do not load together:\n" + test.stderr[-1500:])
    _say("packages", "ok: " + test.stdout.strip().splitlines()[-1])


def _download(url: str, dest: Path, label: str) -> None:
    """Download with resume, so a broken connection does not start again from zero."""
    import requests
    part = dest.with_suffix(".part")
    last_error, shown = None, 0.0
    for _ in range(8):
        have = part.stat().st_size if part.exists() else 0
        try:
            with requests.get(url, stream=True, timeout=60, headers={"Range": f"bytes={have}-"} if have else {}) as r:
                if r.status_code == 416:                           # nothing left to fetch
                    break
                r.raise_for_status()
                if r.status_code != 206:
                    have = 0
                total = have + int(r.headers.get("Content-Length", 0))
                with open(part, "ab" if have else "wb") as f:
                    for block in r.iter_content(1 << 20):
                        f.write(block)
                        have += len(block)
                        if time.time() - shown > 15:
                            shown = time.time()
                            _say(label, f"{have / 1e9:.1f} of {total / 1e9:.1f} GB")
            if not total or have >= total:
                break
        except requests.RequestException as e:
            last_error = e
            time.sleep(3)
    else:
        raise ConnectionError(f"Could not download {url}: {last_error}. Run this cell again; it continues where it stopped.")
    part.replace(dest)


def _find_ollama() -> str:
    exe = "ollama.exe" if platform.system() == "Windows" else "ollama"
    places = [shutil.which("ollama"), SETUP_HOME / "ollama" / "bin" / exe, Path.home() / ".local" / "bin" / exe, f"/usr/local/bin/{exe}",
              Path(os.environ.get("LOCALAPPDATA", "/none")) / "Programs" / "Ollama" / exe]
    return next((str(p) for p in places if p and Path(p).is_file()), "")


def _server_up(host: str) -> bool:
    import requests
    s = requests.Session()
    s.trust_env = False
    try:
        return s.get(f"{host}/api/tags", timeout=5).ok
    except requests.RequestException:
        return False


def setup_ollama() -> str:
    """Make sure an Ollama server answers; return its address."""
    raw = (os.environ.get("OLLAMA_HOST") or "127.0.0.1:11434").split("://")[-1].rstrip("/").replace("0.0.0.0", "127.0.0.1")
    address = raw if ":" in raw else raw + ":11434"
    host = os.environ["OLLAMA_HOST"] = f"http://{address}"
    if _server_up(host):
        _say("ollama", f"server already running at {host}")
        return host
    exe = _find_ollama()
    if not exe:
        if platform.system() != "Linux" or platform.machine() not in ("x86_64", "AMD64"):
            raise RuntimeError("Ollama is not installed. Install it from https://ollama.com/download and run this cell again.")
        _say("ollama", "not installed; downloading it into your home folder (1.7 GB, no admin rights needed)")
        SETUP_HOME.mkdir(parents=True, exist_ok=True)
        archive = SETUP_HOME / "ollama.tar.zst"
        _download(os.environ.get("OLLAMA_URL", OLLAMA_URL), archive, "ollama")
        import zstandard
        _say("ollama", "unpacking (GPU libraries are left out: this machine has no GPU)")
        target = SETUP_HOME / "ollama"
        with open(archive, "rb") as f, tarfile.open(fileobj=zstandard.ZstdDecompressor().stream_reader(f), mode="r|") as tar:
            for m in tar:
                if not any(g in m.name.lower() for g in ("cuda", "rocm", "vulkan", "mlx")):
                    tar.extract(m, target, **({"filter": "data"} if hasattr(tarfile, "data_filter") else {}))
        archive.unlink()
        exe = _find_ollama()
        if not exe:
            raise RuntimeError(f"Ollama was unpacked to {target}, but its program file is missing there.")
    SETUP_HOME.mkdir(parents=True, exist_ok=True)
    log = SETUP_HOME / "ollama_server.log"
    with open(log, "ab") as out:
        subprocess.Popen([exe, "serve"], stdout=out, stderr=out, stdin=subprocess.DEVNULL, start_new_session=True,
                         env={"LLAMA_ARG_CACHE_RAM": "0",          # do not keep old prompts in memory: it grows by gigabytes
                              **os.environ, "OLLAMA_HOST": address})
    for _ in range(60):
        if _server_up(host):
            _say("ollama", f"server started at {host} ({exe})")
            return host
        time.sleep(1)
    raise RuntimeError(f"Ollama did not start. Last lines of {log}:\n" + log.read_text(errors="replace")[-1500:])


def _pull(host: str, model: str) -> None:
    import requests
    s = requests.Session()
    s.trust_env = False
    error, shown = "", 0.0
    for _ in range(6):                                             # Ollama resumes a partial download by itself
        try:
            with s.post(f"{host}/api/pull", json={"model": model}, stream=True, timeout=(10, 600)) as r:
                for line in r.iter_lines():
                    d = json.loads(line) if line else {}
                    if d.get("error"):
                        raise RuntimeError(d["error"])
                    if d.get("status") == "success":
                        return
                    if d.get("total", 0) > 1e8 and time.time() - shown > 15:
                        shown = time.time()
                        _say("model", f"{model}: {d.get('completed', 0) / 1e9:.1f} of {d['total'] / 1e9:.1f} GB")
        except (requests.RequestException, RuntimeError, ValueError) as e:
            error = str(e)
            time.sleep(5)
    raise ConnectionError(f"Could not download the model '{model}': {error}")


def setup_models(host: str) -> None:
    import requests
    s = requests.Session()
    s.trust_env = False

    def installed(model: str) -> bool:
        names = {m["name"] for m in s.get(f"{host}/api/tags", timeout=10).json().get("models") or []}
        return model in names or f"{model}:latest" in names

    main = os.environ.get("OLLAMA_MODEL") or "llama3.1:8b"
    small = os.environ.get("OLLAMA_FALLBACK_MODEL") or "llama3.2:3b"
    if not installed(main):
        try:
            ram = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 1e9
        except (AttributeError, ValueError, OSError):
            ram = 99.0
        free = shutil.disk_usage(Path.home()).free / 1e9
        if main == "llama3.1:8b" and (ram < 12 or free < 8):
            _say("model", f"{main} needs about 12 GB memory and 8 GB disk; this machine has {ram:.0f} and {free:.0f} GB. Using {small}.")
            main = small
        if not installed(main):
            _say("model", f"downloading {main}")
            _pull(host, main)
        os.environ["OLLAMA_MODEL"] = main
    _say("model", f"answers: {main}")
    judge = os.environ.get("JUDGE_MODEL")
    if judge:
        if not installed(judge):
            _say("model", f"downloading judge {judge}")
            _pull(host, judge)
        _say("model", f"judge: {judge}")

    code = ("import sys; from huggingface_hub import snapshot_download as d\n"
            "for m in sys.argv[1:]: d(m, allow_patterns=['*.json','*.txt','*.safetensors'], ignore_patterns=['onnx/*','openvino/*'])")
    names = [os.environ.get("QA_MODEL") or "deepset/roberta-base-squad2", os.environ.get("EMBED_MODEL") or "sentence-transformers/all-MiniLM-L6-v2"]
    _say("model", "checking " + " and ".join(names) + " (600 MB the first time)")
    for attempt in range(3):
        got = subprocess.run([sys.executable, "-c", code, *[n for n in names if not Path(n).exists()]], capture_output=True, text=True)
        if got.returncode == 0:
            return
        time.sleep(5)
    raise ConnectionError("Could not download the Hugging Face models:\n" + got.stderr[-1000:])


def setup_everything() -> None:
    t0 = time.time()
    setup_artifacts_folder()
    setup_dataset()                                                # first, because only you can fix it if it is missing
    setup_packages()
    setup_models(setup_ollama())
    _say("READY", f"in {(time.time() - t0) / 60:.1f} min. Results will go to '{os.environ.get('ARTIFACTS_DIR') or 'artifacts'}'.")


# %% [module-only]
if __name__ == "__main__":
    setup_everything()
