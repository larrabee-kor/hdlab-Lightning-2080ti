# RTX 2080 Ti용 HDLab Lightning

[English](README.md) · [원본 README](docs/UPSTREAM_README.md)

[HDLab Lightning](https://github.com/pora1245/hdlab-Lightning/tree/c2dcadf44f9fa73e6526dff7534d7745eef0550b)의 코드를 수정한 파생판입니다. 원본에 없던 Turing(sm_75) 지원을 추가하고 RTX 2080 Ti 11GB 한 장에서 Muse Glimmer 1.5 30B FITQ를 실행하도록 최적화했습니다. 한국어 답변에는 **t3**를 권합니다. 생성 속도가 중요하거나 같은 긴 입력을 반복한다면 **t2**를 써 보세요.

## 측정 결과

| 엔진 | 양자화 | 평균 생성 속도(토큰/초) | 수동 채점 |
|---|---|---:|---:|
| 이 파생판 | FITQ t3 | 40.38 | 20/20 |
| 이 파생판 | FITQ t2 | 59.63 | 19/20 |
| llama.cpp (5595b906) | IQ3_XXS | 22.25 | 20/20 |

**양자화 방식이 달라 엔진만의 성능 차이를 알 수 없습니다.** WSL에서 RTX 2080 Ti 한 대로 측정했고 한국어 질문 20개는 작은 표본입니다.

온도 0, 최대 출력 4,096토큰으로 설정하고 입력 처리 시간을 제외한 문항별 생성 속도의 평균을 냈습니다. llama.cpp의 대화 서식과 시작 토큰을 맞춰 20문항 모두 입력 토큰 수가 일치했습니다. 서버가 토큰 ID를 제공하지 않아 ID까지 직접 비교하지는 못했습니다. 추론과 최종 답을 분리해 최종 답을 수동으로 채점했습니다. llama.cpp 측정 도중 짧은 요청 한 건이 추가로 들어와 속도에 영향을 줬을 수 있습니다.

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
- 3L·5L 초안 모델을 쓰면 온도 0에서도 단독 실행과 다른 글이 나와 권하지 않습니다.

## 출처와 라이선스

- [HDLab Lightning](https://github.com/pora1245/hdlab-Lightning)과 이 파생판은 [Apache-2.0](LICENSE)을 따릅니다. 원저작자와 변경 사항은 [NOTICE](NOTICE)에 적었습니다.
- [Muse Glimmer 1.5 30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B)와 [pora1245 FITQ 모델](https://huggingface.co/pora1245/Muse-Glimmer-1.5-30B-FITQ-Lightning)은 Apache-2.0과 [모델 사용 정책](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/main/USAGE_POLICY.md)을 명시합니다.
- 비교에는 [llama.cpp](https://github.com/ggml-org/llama.cpp)([MIT](https://github.com/ggml-org/llama.cpp/blob/master/LICENSE))와 [ISTA-DASLab GGUF 모델](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF)(Apache-2.0)을 사용했습니다.
