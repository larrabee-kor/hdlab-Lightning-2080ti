# HDLab Lightning for RTX 2080 Ti

[한국어](README.ko.md) · [Original README](docs/UPSTREAM_README.md)

This is a modified fork of [HDLab Lightning](https://github.com/pora1245/hdlab-Lightning/tree/c2dcadf44f9fa73e6526dff7534d7745eef0550b). It adds Turing (sm_75) support and tunes Muse Glimmer 1.5 30B FITQ inference for a single 11 GB RTX 2080 Ti. Start with **t3** for Korean answers. Try **t2** for faster decoding or repeated long prompts.

## Measurements

| Engine | Weights | Mean decode tokens/s | Manually correct |
|---|---|---:|---:|
| This fork | FITQ t3 | 40.38 | 20/20 |
| This fork | FITQ t2 | 59.63 | 19/20 |
| llama.cpp (5595b906) | IQ3_XXS | 22.25 | 20/20 |

These are results for **different quantizations**. The comparison cannot isolate engine speed. We tested only one RTX 2080 Ti under WSL and a small sample of 20 Korean questions.

We averaged per-question generation rates, excluding prompt processing, at temperature 0 with a 4,096-token output budget. We used the llama.cpp chat template and matched the beginning-of-sequence token and prompt counts on all 20 inputs. The gateway did not expose token IDs for direct comparison. We graded final answers separately from reasoning. One extra short request reached llama.cpp during its run and may have affected timing.

## Build and download

Use an x86-64 Linux shell under WSL with a working NVIDIA GPU, CUDA Toolkit (tested with 13.3.1), CMake 3.24+, Make, a C++20 compiler, Python 3.10+, Rust **1.100.1** and the Hugging Face CLI (`hf`). Run from the repository root with CUDA tools on PATH. Use the default Cargo target directory.

```bash
cargo test --workspace --locked
cmake --preset sm75
cmake --build build/sm75 --target hdlab_backend -j 1
HDLAB_BACKEND_LIB_DIR="$PWD/build/sm75/cuda" cargo build --release --locked -j 4 --bin hdlab-serve --bin hdlab-worker
```

Review the model terms below. Weights are downloaded separately. Set `variant=t2` before downloading to use the faster profile.

```bash
variant=t3
hf download pora1245/Muse-Glimmer-1.5-30B-FITQ-Lightning \
  --revision 95704b4b96045d45f6229c68e822484af3dbc97f \
  --include "$variant/*" LICENSE USAGE_POLICY.md --local-dir "$PWD/models"
```

## Serve locally

Keep the same Bash shell for all steps. Run one profile at a time. The server binds only to 127.0.0.1. Set `HDLAB_PORT` to an unused port if needed. The key stays in the environment.

```bash
export HDLAB_API_KEY="$(python3 -c 'import secrets; print(secrets.token_hex(32))')"
export HDLAB_PORT=8080
bash scripts/start.sh "$variant" "$PWD/models/$variant" &
server_pid=$!
```

Wait for readiness and send one request. The example prints only the final answer and finish reason.

```bash
python3 - <<'PY'
import json, os, time, urllib.request
base = "http://127.0.0.1:" + os.environ["HDLAB_PORT"]
headers = {"Authorization": "Bearer " + os.environ["HDLAB_API_KEY"],
           "Content-Type": "application/json"}
client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
for _ in range(120):
    try:
        with client.open(urllib.request.Request(base + "/health/ready", headers=headers), timeout=2):
            break
    except OSError:
        time.sleep(1)
else:
    raise SystemExit("Server did not become ready")
body = {"model": "muse-glimmer-1.5", "temperature": 0, "max_tokens": 4096,
        "messages": [{"role": "user", "content": "대한민국의 수도는 어디인가요? 도시 이름 하나만 답하세요."}]}
request = urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(), headers)
with client.open(request, timeout=300) as response:
    choice = json.load(response)["choices"][0]
print(choice["message"]["content"], choice["finish_reason"])
PY
```

Stop the server and wait for the worker to exit.

```bash
bash scripts/stop.sh "$server_pid"
wait "$server_pid"
unset HDLAB_API_KEY
```

## What changed

The single-target `75-real` preset uses a 48 KiB FITQ tile budget. The CUDA port splits integer matrix operations into Turing instructions, emulates BF16 matrix operations with FP32 accumulation, and substitutes synchronous copies and warp shuffles for newer GPU instructions. GPU tests cover matrix math, partial copies, attention, KV storage and packed t2 arithmetic.

Both profiles use CUDA graphs, RHT INT8 KV, host embedding offload and no draft or vision. The t3 configuration reduces concurrency, prefill chunks and reserved memory to fit 11 GB.

| Profile | Active requests | Chunk tokens | Guard |
|---|---:|---:|---:|
| [t3](configs/2080ti-t3.toml) | 1 | 128 | 128 MiB |
| [t2](configs/2080ti-t2.toml) | 4 | 512 | 512 MiB |

## Limits

- With the measured t3 allocation, formatted input plus requested maximum output could total **14,144 tokens**. Reserving 4,096 leaves 10,048 for input. Other GPU workloads can reduce available memory.
- On a repeat of an 8,200-token prompt in the same process, t3 reused zero tokens for unknown reasons. t2 reused 8,192. Both runs hit the 512-token output cap in this cache test.
- Reasoning can consume the entire output budget and leave the final answer empty. Check for `finish_reason=length`.
- The 3L and 5L drafts diverged from standalone output even at temperature zero. Leave them disabled.

## Sources and licenses

- [HDLab Lightning](https://github.com/pora1245/hdlab-Lightning) and this fork use [Apache-2.0](LICENSE). See [NOTICE](NOTICE) for attribution and changes.
- [Muse Glimmer 1.5 30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) and [pora1245 FITQ weights](https://huggingface.co/pora1245/Muse-Glimmer-1.5-30B-FITQ-Lightning) list Apache-2.0 and the [Muse Glimmer Usage Policy](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/main/USAGE_POLICY.md).
- The comparison used [llama.cpp](https://github.com/ggml-org/llama.cpp) ([MIT](https://github.com/ggml-org/llama.cpp/blob/master/LICENSE)) with [ISTA-DASLab GGUF weights](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF) (Apache-2.0).
