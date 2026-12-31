# RTX 2080 Ti용 HDLab Lightning

[English](README.md) · [원본 README](docs/UPSTREAM_README.md)

[HDLab Lightning](https://github.com/pora1245/hdlab-Lightning/tree/c2dcadf44f9fa73e6526dff7534d7745eef0550b)의 코드를 수정한 파생판입니다. 원본에 없던 Turing(sm_75) 지원을 추가하고 RTX 2080 Ti 11GB 한 장에서 Muse Glimmer 1.5 30B FITQ를 실행하도록 최적화했습니다. 한국어 답변에는 **t3**를 권합니다. 생성 속도가 중요하거나 같은 긴 입력을 반복한다면 **t2**를 써 보세요.

## 측정 결과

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
- 추측 생성(`C=1`) 값은 64토큰 시험의 값입니다: `tests/models/test_glimmer15_e1.cu`의 DFlash-2 시험(greedy, 64토큰 생성, 초안 없는 greedy 답과 토큰 모두 일치 조건 `greedy=64/64`), 내장 8토큰 프롬프트, 초안 아레나 `n_active=2`, `chunk=128`, `guard=256 MiB`. `t2 + t2-only-5L`: `W=6,456.14 MiB`, `F=181.35 MiB`, KV 450,752 tok; `t2 + t2-only-3L`: `W=6,048.04 MiB`, `F=148.09 MiB`, KV 518,272 tok. `t2`에서는 `3L-kor`·`5L-kor` 초안도 이 시험에서 `64/64`로 일치했습니다. `t3`에서는 3L/5L 초안이 11GB에서 초기화에 실패해(`insufficient memory for FITQ draft KV pages and guard`) `—`입니다. 더 긴 서버 실행 때의 갈림은 한계 절을 보세요.
- 표와 별개의 참고 비교(원본 표에는 없는 행): 같은 카드에서 llama.cpp `5595b90` + `IQ3_XXS` GGUF(3.06 bpw, 11.75 GiB 파일, `-ngl 99 -t 4`)는 `P=512` 834.3 tok/s, decode 23.37 tok/s(`tg128`)입니다. GGUF 압축 방식이 FITQ와 달라 엔진만의 속도 차이는 가릴 수 없습니다.

### 한국어 답변

함께 넣은 두 프로필로 짧은 한국어 문항 20개(사실, 요약, 셈, 지시 따르기, 코드, 글 읽기)를 같은 입력으로 한 번씩 풀었습니다. 온도는 0, `max_tokens=4096`입니다.

| 프로필 | 정답 (사람이 채점) | 평균 생성 속도 |
|---|---:|---:|
| [t3](configs/2080ti-t3.toml) | 20/20 | 40.4 tok/s |
| [t2](configs/2080ti-t2.toml) | 19/20 | 59.6 tok/s |

`t2`가 틀린 것은 지시 따르기 한 문항입니다. 과일이 아닌 것을 고르라는 물음에 '감자' 대신 '없음'이라고 답했습니다. 맞는 답인데 형식이 달라 자동 글자 비교에서 떨어진 것은 사람이 보고 정답으로 인정했습니다. 직접 만든 작은 시험이며 표준 벤치마크가 아닙니다.

## 빌드와 모델 다운로드

WSL의 x86-64 Linux에서 NVIDIA GPU를 사용할 수 있어야 합니다. CUDA Toolkit(실측 13.3.1), CMake 3.24 이상, Make, C++20 컴파일러, Python 3.10 이상, Rust **1.100.1**, Hugging Face CLI(`hf`)를 준비하세요. CUDA 도구를 PATH에 넣고 Cargo 기본 빌드 경로를 사용합니다. 아래 명령은 저장소 최상위에서 실행합니다.

```bash
cargo test --workspace --locked
cmake --preset sm75
cmake --build build/sm75 --target hdlab_backend -j 1
HDLAB_BACKEND_LIB_DIR="$PWD/build/sm75/cuda" cargo build --release --locked -j 4 --bin hdlab-serve --bin hdlab-worker
```

아래 모델 사용 조건을 확인한 뒤 가중치를 따로 받으세요. 속도를 우선한다면 다운로드 전 `variant=t2`로 바꾸세요.

```bash
variant=t3
hf download pora1245/Muse-Glimmer-1.5-30B-FITQ-Lightning \
  --revision 95704b4b96045d45f6229c68e822484af3dbc97f \
  --include "$variant/*" LICENSE USAGE_POLICY.md --local-dir "$PWD/models"
```

## 로컬 실행

시작부터 종료까지 같은 Bash 셸에서 한 번에 한 설정만 실행하세요. 서버는 127.0.0.1에서만 연결을 받습니다. 포트가 사용 중이면 `HDLAB_PORT`를 바꾸세요. API 키는 환경 변수로만 전달합니다.

```bash
export HDLAB_API_KEY="$(python3 -c 'import secrets; print(secrets.token_hex(32))')"
export HDLAB_PORT=8080
bash scripts/start.sh "$variant" "$PWD/models/$variant" &
server_pid=$!
```

서버가 준비되면 질문 한 건을 보내고 최종 답과 종료 사유만 출력합니다.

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

서버를 내리고 작업 프로세스가 종료될 때까지 기다립니다.

```bash
bash scripts/stop.sh "$server_pid"
wait "$server_pid"
unset HDLAB_API_KEY
```

## 변경 사항

`sm75` 프리셋은 `75-real`만 빌드하고 FITQ 타일에 공유 메모리 48 KiB를 배정합니다. 정수 행렬 연산을 Turing 명령으로 나누고 BF16 행렬 연산은 FP32로 누적해 구현했습니다. 최신 GPU 전용 명령 대신 동기 복사와 워프 셔플을 사용합니다. 행렬 연산, 부분 복사, 어텐션, KV 저장과 t2 정수 연산을 확인하는 GPU 시험을 추가했습니다.

두 설정 모두 CUDA 그래프와 RHT INT8 KV를 사용하고 임베딩을 시스템 메모리에 둡니다. 초안 생성과 이미지 입력은 끕니다. t3는 11GB에 맞게 동시 요청 수, 입력 처리 단위와 여유 메모리를 줄였습니다.

| 설정 | 동시 요청 수 | 입력 처리 단위(토큰) | 여유 메모리 |
|---|---:|---:|---:|
| [t3](configs/2080ti-t3.toml) | 1 | 128 | 128 MiB |
| [t2](configs/2080ti-t2.toml) | 4 | 512 | 512 MiB |

## 한계

- 실측한 t3에서 서식을 포함한 입력과 요청한 최대 출력의 합은 **14,144토큰**까지입니다. 출력에 4,096토큰을 예약하면 입력은 최대 10,048토큰입니다. 다른 프로그램이 GPU를 쓰면 가용 메모리가 줄어듭니다.
- 같은 서버에서 8,200토큰 입력을 반복했을 때 t3의 두 번째 요청은 캐시를 재사용하지 못했습니다. 원인은 확인하지 못했습니다. t2는 8,192토큰을 재사용했습니다. 이 시험에서는 두 설정 모두 출력 한도 512토큰에 도달했습니다.
- 긴 추론이 출력 한도를 다 쓰면 최종 답이 비기도 합니다. `finish_reason=length`인지 확인하세요.
- `t2`에서는 64토큰 시험에서 `3L`/`5L` DFlash-2 초안이 모두 초안 없는 답과 일치(`64/64`)했지만, 앞선 더 긴 서버 실행에서는 온도 0에서도 초안을 켠 답의 추론 글이 초안 없는 답과 갈라졌습니다. 그래서 배포 프로필은 초안을 끈 상태입니다. `t3`에서는 11GB 카드에서 초기화되지 않습니다.

## 출처와 라이선스

- [HDLab Lightning](https://github.com/pora1245/hdlab-Lightning)과 이 파생판은 [Apache-2.0](LICENSE)을 따릅니다. 원저작자와 변경 사항은 [NOTICE](NOTICE)에 적었습니다.
- [Muse Glimmer 1.5 30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B)와 [pora1245 FITQ 모델](https://huggingface.co/pora1245/Muse-Glimmer-1.5-30B-FITQ-Lightning)은 Apache-2.0과 [모델 사용 정책](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/main/USAGE_POLICY.md)을 명시합니다.
- 비교에는 [llama.cpp](https://github.com/ggml-org/llama.cpp)([MIT](https://github.com/ggml-org/llama.cpp/blob/master/LICENSE))와 [ISTA-DASLab GGUF 모델](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF)(Apache-2.0)을 사용했습니다.
