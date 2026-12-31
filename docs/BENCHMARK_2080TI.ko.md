# RTX 2080 Ti 측정 결과

[English](BENCHMARK_2080TI.md) · [README](../README.ko.md)

표의 기준과 칸은 이 파생판의 바탕 커밋인 원본 [`c2dcadf`](https://github.com/pora1245/hdlab-Lightning/tree/c2dcadf44f9fa73e6526dff7534d7745eef0550b) README와 같습니다: `B=1` decode, 최대 묶음·동시 처리, 입력 처리, 추측 생성(`C=1`). 나중에 공개된 원본 v0.92.1은 자체 표의 행과 기준을 바꾸었습니다(FITQ 2.0, `5l-kor` 초안, 4K 입력 처리, 문맥 조건을 붙인 최대 동시 처리). 그 코드는 합치지 않았습니다. 아래 모든 실행에서 `post_seal_alloc_calls = 0`, `post_seal delta_bytes = 0`을 확인했습니다. 다만 이 `sm_75` 빌드의 레지스터 흘림은 **0이 아닙니다**: ptxas 기준 545개 엔트리 함수 중 36개에 비영 스택 프레임이 있고(그중 24개에 비영 spill store/load), 최대 272 B 스택, 380 B spill store, 576 B spill load입니다.

| 하드웨어 / OS | 아키텍처 | 시험 모델 | 형식 | `B=1` decode | 최대 묶음 / 동시 처리 | 입력 처리 | 추측 생성(`C=1`) |
|---|---|---|---:|---:|---:|---:|---:|
| RTX 2080 Ti 11 GB (WSL2, Linux) | Turing (`sm_75`) | `Muse-Glimmer 1.5 30B` | `FITQ 1.0 t3` | 41.4 tok/s (NoDraft) | 300.1 tok/s (`B=8`, 사용자당 37.5; `n_active=8`, `pages=640`) | 1,166.5 tok/s (`P=512`, TTFT 438.9 ms; `chunk=512`) / 1,072.1 (`P=1024`, 955.2 ms; `chunk=1024`) | — |
| RTX 2080 Ti 11 GB (WSL2, Linux) | Turing (`sm_75`) | `Muse-Glimmer 1.5 30B` | `FITQ 1.0 t2` | 61.7 tok/s (NoDraft) | 237.1 tok/s (`B=4`, 사용자당 59.3; 프로필) / 934.5 (`B=32`, 사용자당 29.2; `n_active=32`, `logits_rows=64`) | 1,345.8 tok/s (`P=512`, TTFT 380.5 ms) / 1,207.8 (`P=1024`, 847.9 ms; `chunk=1024`) | 134.6 tok/s (`t2-only-5L`, acc 2.71, `64/64`) / 97.9 (`t2-only-3L`, acc 1.52); `n_active=2`, `chunk=128`, `guard=256 MiB` |

| 형식 | `W` | `F` | KV | `post_seal_alloc_calls` |
|---|---:|---:|---:|---:|
| `FITQ 1.0 t3` 프로필 (`n_active=1`, `chunk=128`, `guard=128 MiB`) | 9,522.99 MiB | 193.16 MiB | 14,144 tok (`pages=221`) | 0 |
| `FITQ 1.0 t2` 프로필 (`n_active=4`, `chunk=512`, `guard=512 MiB`) | 5,738.20 MiB | 163.78 MiB | 358,208 tok (`pages=5,597`) | 0 |

- 모든 값은 3회 실행의 가운데 값입니다. 퍼짐이 가장 컸던 것은 `t3` `B=8` 훑기(256.2-301.4 tok/s)이고, 나머지 값은 모두 가운데 값의 0.8% 안이었습니다.
- `B=1` decode는 원본 측정 도구 `tests/models/test_glimmer15_e1.cu`의 `[BENCH] decode B=1` 값입니다(`t2` 행, 도구는 그대로 사용). 이 도구에는 `P=16` 프롬프트 경로가 없고 명시적 `pages`도 넘길 수 없어서 11GB에서 `t3`의 자동 크기 정하기가 실패합니다. 그래서 `tests/models/bench_glimmer15_2080ti.cu`가 같은 bench 블록을 같은 `Driver::forward_raw` 호출로 `t3`에 반복하고 두 행의 `P=16` 프롬프트 경로를 더했습니다. `P=16` 프롬프트 뒤 안정된 생성 속도는 `t3` 42.0 tok/s, `t2` 62.3 tok/s입니다.
- `t3` 프로필은 `chunk=128`입니다. `P=512` 입력 처리는 `chunk=512`로 쟀고(`F=290.66 MiB`, `S_slot=50.27 MiB`), `P=1024`는 `chunk=1024`로 쟀습니다(`t3` `F=420.67 MiB`; `t2` `F=254.78 MiB`, KV 334,976 tok).
- 프로필과 다른 최대 묶음 훑기 설정: `t3` `n_active=8`, `chunk=128`, `guard=128 MiB`, `logits_rows=32`, `pages=640` (KV 40,960 tok); `t2` `n_active=32`, `chunk=512`, `guard=512 MiB`, `logits_rows=64`, KV 136,064 tok. 프로필 자체의 동시 요청 수는 `t3` 1개, `t2` 4개입니다.
- 추측 생성(`C=1`) 값은 64토큰 시험의 값입니다: `tests/models/test_glimmer15_e1.cu`의 DFlash-2 시험(greedy, 64토큰 생성, 초안 없는 greedy 답과 토큰 모두 일치 조건 `greedy=64/64`), 내장 8토큰 프롬프트, 초안 아레나 `n_active=2`, `chunk=128`, `guard=256 MiB`. `t2 + t2-only-5L`: `W=6,456.14 MiB`, `F=181.35 MiB`, KV 450,752 tok; `t2 + t2-only-3L`: `W=6,048.04 MiB`, `F=148.09 MiB`, KV 518,272 tok. `t2`에서는 `3L-kor`·`5L-kor` 초안도 이 시험에서 `64/64`로 일치했습니다. `t3`에서는 3L/5L 초안이 11GB에서 초기화에 실패해(`insufficient memory for FITQ draft KV pages and guard`) `—`입니다. 더 긴 서버 실행 때의 갈림은 [한계](../README.ko.md#한계) 절을 보세요.
- 표와 별개의 참고 비교(원본 표에는 없는 행): 같은 카드에서 llama.cpp `5595b90` + `IQ3_XXS` GGUF(3.06 bpw, 11.75 GiB 파일, `-ngl 99 -t 4`)는 `P=512` 834.3 tok/s, decode 23.37 tok/s(`tg128`)입니다. GGUF 압축 방식이 FITQ와 달라 엔진만의 속도 차이는 가릴 수 없습니다.
