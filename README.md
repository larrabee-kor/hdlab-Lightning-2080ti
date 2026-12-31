# HDLab Lightning for RTX 2080 Ti

[한국어](README.ko.md) · [Original README](docs/UPSTREAM_README.md)

This is a modified fork of [HDLab Lightning](https://github.com/pora1245/hdlab-Lightning/tree/c2dcadf44f9fa73e6526dff7534d7745eef0550b). It adds Turing (sm_75) support and tunes Muse Glimmer 1.5 30B FITQ inference for a single 11 GB RTX 2080 Ti. Start with **t3** for Korean answers. Try **t2** for faster decoding or repeated long prompts.

## Measurements

The table follows the benchmark criteria of the upstream README at this fork's base [`c2dcadf`](https://github.com/pora1245/hdlab-Lightning/tree/c2dcadf44f9fa73e6526dff7534d7745eef0550b): `B=1` decode, peak batch/concurrent, prefill and speculative (`C=1`). Upstream v0.92.1, released later, changed its own rows and metrics (FITQ 2.0, `5l-kor` drafters, 4K prefill and context-qualified peak concurrency); its code was not merged here. Every run below reports `post_seal_alloc_calls = 0` and `post_seal delta_bytes = 0`. Register spills are **not zero** in this `sm_75` build: ptxas reports 36 of 545 entry functions with a non-zero stack frame (24 with non-zero spill stores/loads; maximum 272 B stack, 380 B spill stores, 576 B spill loads).

| Hardware / OS | Arch | Tested model | Format | `B=1` decode | Peak batch / concurrent | Prefill | Speculative (`C=1`) |
|---|---|---|---:|---:|---:|---:|---:|
| RTX 2080 Ti 11 GB (WSL2, Linux) | Turing (`sm_75`) | `Muse-Glimmer 1.5 30B` | `FITQ 1.0 t3` | 41.4 tok/s (NoDraft) | 300.1 tok/s (`B=8`, 37.5/user; `n_active=8`, `pages=640`) | 1,166.5 tok/s (`P=512`, 438.9 ms TTFT; `chunk=512`) / 1,072.1 (`P=1024`, 955.2 ms; `chunk=1024`) | — |
| RTX 2080 Ti 11 GB (WSL2, Linux) | Turing (`sm_75`) | `Muse-Glimmer 1.5 30B` | `FITQ 1.0 t2` | 61.7 tok/s (NoDraft) | 237.1 tok/s (`B=4`, 59.3/user; profile) / 934.5 (`B=32`, 29.2/user; `n_active=32`, `logits_rows=64`) | 1,345.8 tok/s (`P=512`, 380.5 ms TTFT) / 1,207.8 (`P=1024`, 847.9 ms; `chunk=1024`) | 134.6 tok/s (`t2-only-5L`, 2.71 acc, `64/64`) / 97.9 (`t2-only-3L`, 1.52 acc); `n_active=2`, `chunk=128`, `guard=256 MiB` |

| Format | `W` | `F` | KV | `post_seal_alloc_calls` |
|---|---:|---:|---:|---:|
| `FITQ 1.0 t3` profile (`n_active=1`, `chunk=128`, `guard=128 MiB`) | 9,522.99 MiB | 193.16 MiB | 14,144 tok (`pages=221`) | 0 |
| `FITQ 1.0 t2` profile (`n_active=4`, `chunk=512`, `guard=512 MiB`) | 5,738.20 MiB | 163.78 MiB | 358,208 tok (`pages=5,597`) | 0 |

- Each value is the median of 3 runs. The widest run-to-run spread was the `t3` `B=8` sweep (256.2-301.4 tok/s); all other values were within 0.8% of their median.
- `B=1` decode is `[BENCH] decode B=1` from the upstream bench tool `tests/models/test_glimmer15_e1.cu` (`t2` row, tool unchanged). That tool has no `P=16` prompt path and cannot pass an explicit `pages` value, so its auto-sizing fails for `t3` on 11 GB; `tests/models/bench_glimmer15_2080ti.cu` repeats the same bench block through the same `Driver::forward_raw` calls for `t3` and adds the `P=16` prompt path for both rows. `P=16` prompt + steady-state decode: 42.0 tok/s (`t3`), 62.3 tok/s (`t2`).
- The `t3` profile uses `chunk=128`; its `P=512` prefill was measured with `chunk=512` (`F=290.66 MiB`, `S_slot=50.27 MiB`). `P=1024` used `chunk=1024` (`t3` `F=420.67 MiB`; `t2` `F=254.78 MiB`, 334,976 KV tokens).
- Peak sweep settings beyond the profiles: `t3` `n_active=8`, `chunk=128`, `guard=128 MiB`, `logits_rows=32`, `pages=640` (40,960 KV tokens); `t2` `n_active=32`, `chunk=512`, `guard=512 MiB`, `logits_rows=64`, 136,064 KV tokens. The profiles themselves allow 1 (`t3`) and 4 (`t2`) active requests.
- Speculative `C=1` values are from the 64-token test: the DFlash-2 harness of `tests/models/test_glimmer15_e1.cu` (greedy, 64 generated tokens, exact token match against the no-draft greedy answer, `greedy=64/64`), 8-token built-in prompt, draft arena `n_active=2`, `chunk=128`, `guard=256 MiB`. `t2 + t2-only-5L`: `W=6,456.14 MiB`, `F=181.35 MiB`, 450,752 KV tokens; `t2 + t2-only-3L`: `W=6,048.04 MiB`, `F=148.09 MiB`, 518,272 KV tokens. On `t2` the `3L-kor` and `5L-kor` drafters matched `64/64` in this test as well. On `t3` the 3L/5L drafters fail to initialize on 11 GB (`insufficient memory for FITQ draft KV pages and guard`), so `—`. See Limits for the longer server-run divergence.
- For reference only (not in the upstream table), llama.cpp `5595b90` with the `IQ3_XXS` GGUF (3.06 bpw, 11.75 GiB file, `-ngl 99 -t 4`) gives 834.3 tok/s at `P=512` and 23.37 tok/s decode (`tg128`). The GGUF quantization differs from FITQ, so this does not isolate engine speed.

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
