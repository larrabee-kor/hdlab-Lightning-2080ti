# RTX 2080 Ti measurements

[한국어](BENCHMARK_2080TI.ko.md) · [README](../README.md)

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
- Speculative `C=1` values are from the 64-token test: the DFlash-2 harness of `tests/models/test_glimmer15_e1.cu` (greedy, 64 generated tokens, exact token match against the no-draft greedy answer, `greedy=64/64`), 8-token built-in prompt, draft arena `n_active=2`, `chunk=128`, `guard=256 MiB`. `t2 + t2-only-5L`: `W=6,456.14 MiB`, `F=181.35 MiB`, 450,752 KV tokens; `t2 + t2-only-3L`: `W=6,048.04 MiB`, `F=148.09 MiB`, 518,272 KV tokens. On `t2` the `3L-kor` and `5L-kor` drafters matched `64/64` in this test as well. On `t3` the 3L/5L drafters fail to initialize on 11 GB (`insufficient memory for FITQ draft KV pages and guard`), so `—`. See [Limits](../README.md#limits) for the longer server-run divergence.
- For reference only (not in the upstream table), llama.cpp `5595b90` with the `IQ3_XXS` GGUF (3.06 bpw, 11.75 GiB file, `-ngl 99 -t 4`) gives 834.3 tok/s at `P=512` and 23.37 tok/s decode (`tg128`). The GGUF quantization differs from FITQ, so this does not isolate engine speed.
