# HDLab Lightning for RTX 2080 Ti

[한국어](README.ko.md) · [Original README](docs/UPSTREAM_README.md)

This is a modified fork of [HDLab Lightning](https://github.com/pora1245/hdlab-Lightning/tree/c2dcadf44f9fa73e6526dff7534d7745eef0550b). It adds Turing (sm_75) support and tunes Muse Glimmer 1.5 30B FITQ inference for a single 11 GB RTX 2080 Ti. Start with **t3** for Korean answers. Try **t2** for faster decoding or repeated long prompts.

## Which profile to use

| | [t3](configs/2080ti-t3.toml) | [t2](configs/2080ti-t2.toml) |
|---|---:|---:|
| Best for | Korean answers | Speed, several users, repeated long prompts |
| Decode, one request | 41.4 tok/s | 61.7 tok/s |
| Prefill, 512 tokens | 1,166.5 tok/s \* | 1,345.8 tok/s |
| Highest total decode | 300.1 tok/s (8 requests) \* | 934.5 tok/s (32 requests) \* |
| Korean check, 20 prompts | 20/20 | 19/20 |

\* Measured with settings other than the shipped profile; see [Settings](#settings).

## Settings

These are the values changed or chosen for an 11 GB card. The complete files are in [`configs/`](configs).

| Setting | t3 | t2 | Meaning |
|---|---:|---:|---|
| `n_active` | 1 | 4 | Requests processed at the same time |
| `chunk_tokens` | 128 | 512 | Prompt tokens processed per step |
| `guard_bytes` | 134217728 (128 MiB) | 536870912 (512 MiB) | GPU memory left unused as a safety margin |
| `kv_format` | `rht_int8_kv` | `rht_int8_kv` | Compressed KV cache |
| `HDLAB_GLIMMER_HOST_EMBED` (environment) | on (automatic) | on (automatic) | Keeps the 2.5 GiB embedding table in system RAM; automatic on GPUs with 20 GiB or less |
| `draft` | `off` | `off` | No speculative decoding; see [Limits](#limits) |
| KV capacity at startup | 14,144 tokens | 358,208 tokens | Shared by input and output of all active requests |

`scripts/start.sh` also sets `HDLAB_GLIMMER_GRAPH=1` to use CUDA graphs.

The starred results used these settings instead:

| Result | Settings |
|---|---|
| t3 prefill, 512 tokens | `chunk=512` |
| t3, 8 requests | `n_active=8`, `chunk=128`, `guard=128 MiB`, `logits_rows=32`, `pages=640` |
| t2, 32 requests | `n_active=32`, `chunk=512`, `guard=512 MiB`, `logits_rows=64` |

## Measurements

Speeds are medians of 3 runs on one RTX 2080 Ti 11 GB under WSL2. The full table, test conditions, memory use, speculative results and a llama.cpp reference are in [docs/BENCHMARK_2080TI.md](docs/BENCHMARK_2080TI.md).

### Korean answers

Both shipped profiles answered the same 20 short Korean prompts (facts, summaries, arithmetic, instructions, code and reading), once each, with temperature 0 and `max_tokens=4096`.

| Profile | Correct (graded by hand) | Mean decode |
|---|---:|---:|
| [t3](configs/2080ti-t3.toml) | 20/20 | 40.4 tok/s |
| [t2](configs/2080ti-t2.toml) | 19/20 | 59.6 tok/s |

`t2` missed one instruction prompt: asked to pick the item that is not a fruit, it answered "none" instead of "potato". Some correct answers failed a strict automatic string check because of their format and were accepted by hand. This is a small in-house check, not a standard benchmark.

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
- On `t2`, all `3L`/`5L` DFlash-2 drafters matched the no-draft answer in the 64-token test (`64/64` tokens), but an earlier longer server run at temperature zero had the drafted thinking text diverge from the no-draft answer. The shipped profiles therefore keep draft off. On `t3` they cannot initialize on an 11 GB card.

## Sources and licenses

- [HDLab Lightning](https://github.com/pora1245/hdlab-Lightning) and this fork use [Apache-2.0](LICENSE). See [NOTICE](NOTICE) for attribution and changes.
- [Muse Glimmer 1.5 30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) and [pora1245 FITQ weights](https://huggingface.co/pora1245/Muse-Glimmer-1.5-30B-FITQ-Lightning) list Apache-2.0 and the [Muse Glimmer Usage Policy](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/main/USAGE_POLICY.md).
- The comparison used [llama.cpp](https://github.com/ggml-org/llama.cpp) ([MIT](https://github.com/ggml-org/llama.cpp/blob/master/LICENSE)) with [ISTA-DASLab GGUF weights](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF) (Apache-2.0).
