# RTX 2080 Ti용 HDLab Lightning

[English](README.md) · [원본 README](docs/UPSTREAM_README.md)

[HDLab Lightning](https://github.com/pora1245/hdlab-Lightning/tree/c2dcadf44f9fa73e6526dff7534d7745eef0550b)의 코드를 수정한 파생판입니다. 원본에 없던 Turing(sm_75) 지원을 추가하고 RTX 2080 Ti 11GB 한 장에서 Muse Glimmer 1.5 30B FITQ를 실행하도록 최적화했습니다. 한국어 답변에는 **t3**를 권합니다. 생성 속도가 중요하거나 같은 긴 입력을 반복한다면 **t2**를 써 보세요.

## 어떤 프로필을 쓸까

| | [t3](configs/2080ti-t3.toml) | [t2](configs/2080ti-t2.toml) |
|---|---:|---:|
| 알맞은 용도 | 한국어 답변 | 속도, 여러 명이 함께 사용, 긴 입력 반복 |
| 생성 속도, 요청 1개 | 41.4 tok/s | 61.7 tok/s |
| 입력 처리, 512토큰 | 1,166.5 tok/s \* | 1,345.8 tok/s |
| 생성 속도 합계 최고 | 300.1 tok/s (요청 8개) \* | 934.5 tok/s (요청 32개) \* |
| 한국어 20문항 | 20/20 | 19/20 |

\* 함께 넣은 프로필과 다른 설정으로 잰 값입니다. [설정값](#설정값)을 보세요.

## 설정값

11GB 카드에 맞게 바꾸거나 고른 값입니다. 전체 파일은 [`configs/`](configs)에 있습니다.

| 설정 | t3 | t2 | 뜻 |
|---|---:|---:|---|
| `n_active` | 1 | 4 | 동시에 처리하는 요청 수 |
| `chunk_tokens` | 128 | 512 | 한 번에 처리하는 입력 토큰 수 |
| `guard_bytes` | 134217728 (128 MiB) | 536870912 (512 MiB) | 여유로 비워 두는 GPU 메모리 |
| `kv_format` | `rht_int8_kv` | `rht_int8_kv` | 압축한 KV 캐시 |
| `HDLAB_GLIMMER_HOST_EMBED` (환경 변수) | 켜짐 (자동) | 켜짐 (자동) | 임베딩 표 2.5GiB를 시스템 메모리에 둠. 20GiB 이하 GPU에서 자동 |
| `draft` | `off` | `off` | 추측 생성 끔. [한계](#한계) 참고 |
| 시작할 때의 KV 용량 | 14,144토큰 | 358,208토큰 | 동시 요청의 입력과 출력이 함께 씀 |

`scripts/start.sh`는 CUDA 그래프를 쓰도록 `HDLAB_GLIMMER_GRAPH=1`도 설정합니다.

별표가 붙은 결과는 아래 설정으로 쟀습니다.

| 결과 | 설정 |
|---|---|
| t3 입력 처리, 512토큰 | `chunk=512` |
| t3, 요청 8개 | `n_active=8`, `chunk=128`, `guard=128 MiB`, `logits_rows=32`, `pages=640` |
| t2, 요청 32개 | `n_active=32`, `chunk=512`, `guard=512 MiB`, `logits_rows=64` |

## 측정 결과

속도는 WSL2의 RTX 2080 Ti 11GB 한 장에서 3회 잰 값의 가운데 값입니다. 전체 표, 시험 조건, 메모리 사용량, 추측 생성 결과, llama.cpp 참고 값은 [docs/BENCHMARK_2080TI.ko.md](docs/BENCHMARK_2080TI.ko.md)에 있습니다.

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
