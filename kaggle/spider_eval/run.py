"""
Kaggle GPU kernel (T4 x2): the NL2SQL pipeline on every Spider dev question, with an open
model served by vLLM on the same machine.

Inputs: the code dataset <owner>/nl2sql-src (kaggle/package_code.sh, one commit, in
COMMIT) and Spider 1.0 (hungnguyensota/spider-1-0). That copy is a third-party upload, so
it is checked first: dev.json must equal the official dev split on Hugging Face
(xlangai/spider), and every gold query must run.

Steps:
  1. a Python 3.12 virtual environment (uv) with requirements.txt and vLLM
  2. the Spider checks, written to spider_check.json
  3. vllm serve MODEL in float16 across both T4s (Turing has no bfloat16), with tool
     calling on (the hermes parser, for Qwen), until it answers
  4. for each system in SYSTEMS: a smoke run on the first SMOKE questions (the kernel stops
     if most fail to generate, so a broken setup does not spend the GPU quota), then
     benchmarks/run_spider.py on all of dev
Outputs in /kaggle/working/out: <system>/ (summary.json, per_question.csv, traces.jsonl for
the agent, smoke/), spider_check.json, vllm_log_tail.txt, run.json, pip_freeze.txt.
"""

import glob
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request

MODEL = "Qwen/Qwen2.5-Coder-7B-Instruct"
SYSTEMS = ("agent",)   # any of "pipeline" (the original chain) and "agent"; each writes to out/<system>/
MAX_STEPS = 10
WORKERS = 16
SMOKE = 20
MAX_MODEL_LEN = 16384

CODE, VENV, OUT, SPIDER = "/tmp/nl2sql", "/tmp/venv", "/kaggle/working/out", "/tmp/spider"
PY = f"{VENV}/bin/python"
PORT = 8000


def sh(cmd, env=None, check=True):
    print(f"\n$ {cmd}", flush=True)
    return subprocess.run(cmd, shell=True, check=check, env=env, cwd=CODE if os.path.exists(CODE) else None)


def fetch_code() -> str:
    if os.path.exists(CODE):
        shutil.rmtree(CODE)
    tars = glob.glob("/kaggle/input/**/nl2sql-src.tar.gz", recursive=True)
    if tars:
        os.makedirs(CODE)
        with tarfile.open(tars[0]) as t:
            t.extractall(CODE, filter="data")
    else:  # Kaggle unpacks archives on upload
        hits = glob.glob("/kaggle/input/**/benchmarks/run_spider.py", recursive=True)
        if not hits:
            raise SystemExit("Code dataset not found: attach <owner>/nl2sql-src.")
        shutil.copytree(os.path.dirname(os.path.dirname(hits[0])), CODE)
    commits = glob.glob("/kaggle/input/**/COMMIT", recursive=True)
    return open(commits[0]).read().strip() if commits else "unknown"


def copy_spider() -> None:
    """Copy Spider to /tmp: the official comparison opens databases read-write."""
    for dev in glob.glob("/kaggle/input/**/dev.json", recursive=True):
        root = os.path.dirname(dev)
        if os.path.exists(f"{root}/tables.json") and os.path.isdir(f"{root}/database"):
            shutil.copytree(root, SPIDER, ignore=shutil.ignore_patterns("test_database", "*.sql"))
            return
    raise SystemExit("Spider not found: attach hungnguyensota/spider-1-0.")


def official_dev_split(path: str) -> bool:
    """Save the official dev split (Hugging Face xlangai/spider) as JSON; False if unreachable."""
    try:
        import pandas as pd

        with urllib.request.urlopen("https://huggingface.co/api/datasets/xlangai/spider/parquet", timeout=60) as r:
            index = json.load(r)
        urls = next(splits["validation"] for splits in index.values() if "validation" in splits)
        rows = pd.concat([pd.read_parquet(u) for u in urls])[["db_id", "question", "query"]]
        rows.to_json(path, orient="records")
        return True
    except Exception as e:
        print(f"official split unavailable: {e}", flush=True)
        return False


def check_spider() -> dict:
    have_ref = official_dev_split("/tmp/official_dev.json")
    script = f"""
import json, sys
sys.path.insert(0, {CODE!r})
from benchmarks.spider_check import compare, gold_queries_run
dev = json.load(open({SPIDER + '/dev.json'!r}))
out = {{"reference": None}}
if {have_ref}:
    out["reference"] = compare(dev, json.load(open("/tmp/official_dev.json")))
out["gold"] = gold_queries_run(dev, lambda d: f"{SPIDER}/database/{{d}}/{{d}}.sqlite")
json.dump(out, open({OUT + '/spider_check.json'!r}, "w"), indent=2)
print(json.dumps(out)[:2000])
"""
    with open("/tmp/check_spider.py", "w") as f:   # a file, not -c: the shell would mangle newlines
        f.write(script)
    sh(f"{PY} -W ignore::SyntaxWarning /tmp/check_spider.py")
    return json.load(open(f"{OUT}/spider_check.json"))


def start_vllm() -> subprocess.Popen:
    log = open("/tmp/vllm.log", "w")
    cmd = (f"{VENV}/bin/vllm serve {MODEL} --dtype float16 --tensor-parallel-size 2 "
           f"--max-model-len {MAX_MODEL_LEN} --gpu-memory-utilization 0.90 --port {PORT} "
           f"--enable-auto-tool-choice --tool-call-parser hermes")
    print(f"\n$ {cmd}", flush=True)
    proc = subprocess.Popen(cmd, shell=True, stdout=log, stderr=subprocess.STDOUT,
                            env={**os.environ, "HF_HOME": "/tmp/hf"})
    deadline = time.time() + 40 * 60
    while time.time() < deadline:
        if proc.poll() is not None:
            raise SystemExit("vLLM exited:\n" + open("/tmp/vllm.log").read()[-6000:])
        try:
            with urllib.request.urlopen(f"http://localhost:{PORT}/v1/models", timeout=5) as r:
                if r.status == 200:
                    print("vLLM is serving", flush=True)
                    return proc
        except Exception:
            time.sleep(15)
    raise SystemExit("vLLM did not start in 40 minutes:\n" + open("/tmp/vllm.log").read()[-6000:])


def evaluate(system: str, out: str, limit=None) -> dict:
    env = {**os.environ, "LLM_BASE_URL": f"http://localhost:{PORT}/v1", "LLM_API_KEY": "EMPTY",
           "MODEL_NAME": MODEL, "CODE_COMMIT": COMMIT}
    extra = f" --limit {limit}" if limit else ""
    sh(f"{PY} -W ignore::SyntaxWarning -m benchmarks.run_spider --spider-dir {SPIDER} --out {out} "
       f"--system {system} --max-steps {MAX_STEPS} --workers {WORKERS}{extra}", env=env)
    return json.load(open(f"{out}/summary.json"))


def main() -> None:
    global COMMIT
    start = time.time()
    os.makedirs(OUT, exist_ok=True)
    COMMIT = fetch_code()
    sh("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv", check=False)
    copy_spider()
    sh(f"{sys.executable} -m pip install -q uv")
    sh(f"{sys.executable} -m uv venv --clear --seed --python 3.12 {VENV}")
    sh(f"{sys.executable} -m uv pip install --python {PY} -q -r requirements.txt vllm")
    installed = time.time()
    check = check_spider()
    ref = check.get("reference")
    if (ref and not ref["all_identical"]) or check["gold"]["failed"]:
        raise SystemExit(f"Spider copy failed its checks: {json.dumps(check)[:2000]}")

    server = start_vllm()
    served = time.time()
    accuracy = {}
    try:
        for system in SYSTEMS:
            smoke = evaluate(system, f"{OUT}/{system}/smoke", limit=SMOKE)
            if smoke["by_status"]["generation_error"] > SMOKE // 2:
                raise SystemExit(f"Most {system} smoke questions failed to generate; see {system}/smoke/")
            accuracy[system] = evaluate(system, f"{OUT}/{system}")["execution_accuracy"]
    finally:
        server.terminate()
        shutil.copy("/tmp/vllm.log", "/tmp/vllm_full.log")
        with open(f"{OUT}/vllm_log_tail.txt", "w") as f:
            f.write(open("/tmp/vllm_full.log").read()[-20000:])
        sh(f"{PY} -m pip freeze > {OUT}/pip_freeze.txt", check=False)
    vllm_version = subprocess.run(f"{PY} -c 'import vllm; print(vllm.__version__)'", shell=True,
                                  capture_output=True, text=True).stdout.strip()
    with open(f"{OUT}/run.json", "w") as f:
        json.dump({"commit": COMMIT, "model": MODEL, "systems": list(SYSTEMS), "vllm": vllm_version, "workers": WORKERS,
                   "spider_reference_checked": ref is not None,
                   "install_minutes": round((installed - start) / 60, 1),
                   "server_start_minutes": round((served - installed) / 60, 1),
                   "total_minutes": round((time.time() - start) / 60, 1),
                   "execution_accuracy": accuracy}, f, indent=2)
    print(f"done in {(time.time() - start) / 60:.1f} min: accuracy {accuracy}", flush=True)


COMMIT = "unknown"

if __name__ == "__main__":
    main()
