#!/usr/bin/env bash
# Run on a dedicated 4- or 8-GPU Linux host from an empty directory.
# Usage: bash specforge-first-run.sh [check|train|compare]
set -euo pipefail
action=${1:-check}
case "$action" in
    check|train|compare) ;;
    *) echo "Choose check, train or compare." >&2; exit 2 ;;
esac
if [[ $(uname -s) != Linux ]] || ! command -v nvidia-smi >/dev/null; then
    echo "Run this on your Linux NVIDIA server. Check that nvidia-smi works there." >&2
    exit 1
fi
# Pyxis users can mount a persistent directory at /demo and use --inside.
if [[ ${2:-} != --inside ]]; then
    if ! docker info >/dev/null; then
        echo "Check docker info and your access to the Docker daemon." >&2
        exit 1
    fi
    work="$PWD/specforge-demo"
    mkdir -p -m 700 "$work"
    echo "Keeping files in $work"
    df -h "$work"
    image=lmsysorg/specforge:v0.3.0@sha256:2107764219373865fcd35d5f86c53ca463f0dd70273a73b74b535284ea393240
    exec docker run --rm --gpus all --ipc=host \
        --mount "type=bind,source=$work,target=/demo" \
        --mount "type=bind,source=$(realpath "$0"),target=/first-run.sh,readonly" \
        "$image" bash /first-run.sh "$action" --inside
fi

cd /sgl-workspace/SpecForge
export HF_HOME=/demo/hf PYTHONUNBUFFERED=1
test -w /demo || { echo "Mount a writable directory at /demo." >&2; exit 1; }
nvidia-smi --query-gpu=index,name,memory.free,memory.total --format=csv
cfg=examples/configs/online/disaggregated/managed-local/qwen3-8b-dflash-1server-dp7.yaml
if [[ "$action" == compare ]]; then
    if [[ ! -s /demo/latest/draft/config.json ]]; then
        echo "No exported draft here. Run train in this same host directory first." >&2
        exit 1
    fi
    run=$(readlink -f /demo/latest)
    [[ "$run" == /demo/run-* ]] || { echo "Unexpected draft path." >&2; exit 1; }
    echo "Comparing the last successful export in specforge-demo/${run##*/}/draft"
    report=$(mktemp -d "$run/compare-XXXXXXXX")
    chmod 755 "$report"
    CUDA_VISIBLE_DEVICES=0 specforge benchmark -c examples/benchmarks/dflash_matrix.yaml \
        --model Qwen/Qwen3-8B --draft-model "$run/draft" \
        --task gsm8k:8 --max-new-tokens 256 --concurrency 1 \
        --output-dir "$report" --name demo \
        'matrix=[{label: baseline}, {label: draft, algorithm: DFLASH}]' \
        2>&1 | tee "$report/benchmark.log"
    python - "$report" <<'PY'
import json, math, pathlib, sys
report = next(pathlib.Path(sys.argv[1]).glob("demo_*.json"))
rows = json.loads(report.read_text())["runs"]
metrics = {r["config"]["label"]: r["metrics"] for r in rows}
if len(rows) != 2 or set(metrics) != {"baseline", "draft"} or any(
    m["num_failed"] != 0 or not math.isfinite(m["throughput_tokens_per_second"])
    or m["num_samples"] != 8 or m["throughput_tokens_per_second"] <= 0
    for m in metrics.values()
):
    raise SystemExit("Incomplete report. Inspect benchmark.log before comparing.")
ratio = metrics["draft"]["throughput_tokens_per_second"] / metrics["baseline"]["throughput_tokens_per_second"]
print(f"COMPARISON COMPLETE   draft / baseline = {ratio:.2f}x on these 8 questions")
print("Saved", "specforge-demo/" + str(report.relative_to("/demo")))
PY
    exit 0
fi
test -s "$cfg"
command -v specforge
command -v mooncake_master
gpus=$(python -c 'import torch; print(torch.cuda.device_count())')
python - "$gpus" <<'PY'
import importlib.util, torch, shutil, psutil, sys
count = int(sys.argv[1])
if count not in (4, 8) or not torch.cuda.is_available():
    raise SystemExit("The container needs 4 or 8 GPUs. Check the allocation and NVIDIA Container Toolkit.")
if not importlib.util.find_spec("mooncake.store"):
    raise SystemExit("Missing Mooncake. Check the image tag.")
for i in range(count):
    print(f"GPU {i}   {torch.cuda.get_device_name(i)}   {torch.cuda.mem_get_info(i)[0]/2**30:.1f} GiB free")
print(f"Free disk for runs: {shutil.disk_usage('/demo').free/2**30:.0f} GiB")
print(f"Available host RAM: {psutil.virtual_memory().available/2**30:.0f} GiB")
PY
run=$(mktemp -d /demo/run-XXXXXXXX)
chmod 755 "$run"
echo "This attempt uses specforge-demo/${run##*/}"
echo "Checking the first 2,000 public conversation rows..."
python - "$run/sample.jsonl" <<'PY'
from hashlib import sha256
from itertools import islice
from pathlib import Path
import json, requests, sys
url = ("https://huggingface.co/datasets/yaro1214/open_data/resolve/"
       "17606b704d651cf599622aee3dfdbf944b1d6a47/perfectblend_train_regen_temperature0_no_think.jsonl")
with requests.get(url, stream=True, timeout=(15, 90)) as response:
    response.raise_for_status()
    lines = list(islice(response.iter_lines(chunk_size=65536), 2000))
payload = b"\n".join(lines) + b"\n"
if len(lines) != 2000 or sha256(payload).hexdigest() != "7d9f8208d1e1c70107a6c24a23d0ab4d3a87e0b0bc8ae2817277c87dac8d8869":
    raise SystemExit("Sample checksum mismatch. Check Hugging Face access and retry.")
# Skip long verbatim loops in assistant replies before tokenization.
def looping(text):
    text = text.rstrip(" \n\ufffd")
    return any(text[-4*w:] == text[-w:] * 4 for w in range(128, min(513, len(text)//4 + 1)))

kept = []
for i, line in enumerate(lines, 1):
    turns = json.loads(line)["conversations"]
    replies = [t["content"] for t in turns if t["role"] == "assistant" and t.get("content")]
    if not replies:
        raise SystemExit(f"Missing assistant reply in row {i}.")
    if not any(map(looping, replies)):
        kept.append(line)
payload = b"\n".join(kept) + b"\n"
if sha256(payload).hexdigest() != "d38a1f9f20ab4d87d0275c49e56fc78edc1fd2a4d255b3eb3fdd6d781c0a8631":
    raise SystemExit("Unexpected filtered sample. Check the dataset and script version.")
print(f"Kept {len(kept)} of {len(lines)} rows before tokenization.")
Path(sys.argv[1]).write_bytes(payload)
PY
args=(-c "$cfg" "run_id=demo" "output_dir=$run" "deployment.disaggregated.control_dir=$run/control"
      "data.train_data_path=$run/sample.jsonl" "data.cache_dir=$run/cache" data.build_dataset_num_proc=4
      data.max_prompts=2000 training.max_steps=50 training.save_interval=50)
if [[ $gpus == 4 ]]; then
    args+=(deployment.trainer.nproc_per_node=3
           'deployment.disaggregated.managed_local.trainer_cuda_visible_devices=["1","2","3"]')
fi
specforge train --plan "${args[@]}" > "$run/plan.json"
python - "$run/plan.json" "$gpus" <<'PY'
import json, sys
p = json.load(open(sys.argv[1]))
for key in ("server_capture_error", "managed_rdma_error"):
    if p.get(key):
        raise SystemExit(p[key])
trainers = ",".join(map(str, range(1, int(sys.argv[2]))))
devices = {c["label"]: c["env"].get("CUDA_VISIBLE_DEVICES") for c in
           p["commands"] + [s["command"] for s in p.get("services", [])]}
if (p.get("server_capture") != "plugin" or devices.get("capture-server-0") != "0"
        or devices.get("consumer") != trainers):
    raise SystemExit("Unexpected capture plugin or GPU layout. Inspect plan.json.")
print(f"CHECK PASSED   sample verified   GPU 0 captures   GPUs {trainers} train")
PY
if [[ "$action" == check ]]; then
    echo "No training has started."
    exit 0
fi
echo "Starting 50 steps. The first run downloads Qwen3-8B weights."
specforge train "${args[@]}" 2>&1 | tee "$run/train.log"
ckpt="$run/demo-step50"
if [[ ! -s "$ckpt/training_state.pt" ]]; then
    echo "Step 50 checkpoint missing. Check train.log and control/logs." >&2
    exit 1
fi
specforge export --converter sglang --checkpoint "$ckpt" --output-dir "$run/draft" \
    2>&1 | tee "$run/export.log"
test -s "$run/draft/config.json"
find "$run/draft" -name '*.safetensors' -size +0c -print -quit | grep -q .
ln -sfnT "${run##*/}" /demo/latest
echo "DRAFT SAVED   specforge-demo/${run##*/}/draft"
