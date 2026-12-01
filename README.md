# PDF2LLM-Tuning-Studio

**내 PDF로 로컬 RAG(BM25) vs SFT를 실측 비교하는 스튜디오**입니다.
PDF 문서 → **근거 주소가 검증된 Q&A 데이터셋** → 정책/PII 게이트 → **BM25 RAG vs SFT 동일-계약 실측 비교**까지 한 파이프라인으로 재현합니다.
**Apple Silicon MLX · 로컬 Ollama(`Qwen3.5` · `Gemma 4`)** 실행, **무GPU 소형 SFT(`cook-demo`)**, **CI 증거 검증 게이트**를 기본 제공합니다.

상류(upstream) PDF→Q&A 추출 엔진은 **로컬 Ollama · Azure AI Foundry(Azure OpenAI / Foundry Agent) · AWS Bedrock · OpenAI** 멀티 공급자를 지원하며, 하나의 공개 경량 컨테이너 이미지(GHCR)로 로컬·Azure ML·SageMaker 어디서든 실행할 수 있습니다.

- 금융보안원 AI 개발 강의, 2025

## 🎯 핵심 진입점: 내 PDF로 로컬 RAG(BM25) vs SFT 실측 비교

원본 PDF에서 근거(페이지·요소·인용문)가 검증된 Q&A를 만들고, **Closed-book vs BM25 RAG vs SFT**를 같은 평가 계약으로 비교하는 본 저장소의 중심 워크플로입니다. 합성 한국어 금융 PDF와 결정적 재생 캐시가 포함돼 있어 **자격 증명·GPU·네트워크 없이** 바로 검증할 수 있습니다.

```bash
make install-workflow && make verify-demo          # 60초 오프라인 증명 → [verify-demo] PASS
make ask                                           # A100 6-arm 실측 답 나란히 재생 (오프라인)
make cook-demo && make ask-hf HF=runs/cook_demo    # GPU·토큰 없이 소형 SFT 가중치 학습 → 실시간 추론
make local-presets                                 # Ollama / Apple Silicon MLX 프리셋 점검
make local-compare PRESET=ollama-qwen3.5           # 로컬 RAG vs SFT 비교 (Apple Silicon: PRESET=mlx-gemma4)
```

### 📊 커밋된 A100 3-seed 6-arm 실측 요약 (`Qwen/Qwen3-8B`)

원본 아티팩트: [`historical_final/v1/summary.json`](pdf_qa_extraction/workflows/pdf_native_post_training/benchmarks/pdf_native/historical_final/v1/summary.json) (공공 동결 회귀 코퍼스, BM25 `k=4`, 3 seeds `42/43/44`):

| 실험군 (`Qwen/Qwen3-8B`) | 구성 | EM | F1 (mean±std) | cite-span | size (GB) |
|---|---|---|---|---|---|
| `base_bf16` | Closed-book | `0.000` | `0.215` (`0.2146`) | `0.000` | — |
| `sft_bf16` | Closed-book | `0.000` | `0.218` (`0.2176±0.0036`) | `0.000` | `15.27` |
| `sft_int4_ptq` | Closed-book | `0.000` | `0.222` (`0.2222±0.0032`) | `0.000` | `5.77` |
| `sft_int4_qat` | Closed-book | `0.000` | `0.215` (`0.2146±0.0`) | `0.000` | `5.77` |
| `base_bf16_retrieval` | BM25 `k=4` | `0.000` | `0.333` (`0.3332`) | `0.452` | — |
| **`sft_bf16_retrieval`** | **SFT + BM25 `k=4`** | **`0.226`** (`0.2258`) | **`0.444`** (`0.4442±0.0011`) | **`0.452`** | `15.27` |

- **핵심 결론 (paired bootstrap 95% CI)**: **Closed-book SFT 단독 효과는 유의하지 않고**(`sft_vs_base_closed_book` ΔF1 `+0.008`, CI `[0.0, 0.024]`), **BM25 검색(RAG) 도입**(`retrieval_effect_on_base` ΔF1 `+0.119`, CI `[0.051, 0.198]`, 유의)과 **BM25 RAG + SFT 결합**(`sft_retrieval_vs_base_retrieval` ΔF1 `+0.112`, CI `[0.056, 0.180]`, 유의)에서 유의한 개선이 확인됩니다.
- **재현 3-tier & 워크플로 가이드**: [`workflows/pdf_native_post_training/README.md`](pdf_qa_extraction/workflows/pdf_native_post_training/README.md)
  (`ask` 0-설정 A100 재생 · `ask --hf` / `cook-demo` 실제 파인튜닝 가중치 로드·실시간 추론 · `make bench` GPU 재현 · `publish-hf` 업로드)
- **기대 기준값 (합성 코퍼스 오프라인 게이트)**: `evidence_address_integrity` **1.0** · `policy_quarantined` **0** · `train_rows` **26** · replay EM/F1 **1.0** · 실행마다 동일한 재현 지문.
- **주요 명령**: `make demo-replay`(오프라인) · `make demo-live-ollama`(로컬 Ollama) · `make demo-train-smoke`(CPU SFT 스모크) · `make ask`(질문→답) · `make ask-hf`(HF/로컬 가중치 실로드) · `make cook-demo`(무GPU 소형 SFT) · `make local-presets` · `make local-compare` · `make bench`(GPU 6-arm 재현) · `make publish-hf`(HF 업로드).

### 🍎 Apple Silicon MLX & Ollama (`Qwen3.5` · `Gemma 4`) 로컬 프리셋

클라우드 키·데이터센터 GPU 없이 로컬 머신에서 바로 RAG vs SFT 비교를 실행할 수 있는 4개 프리셋을 제공합니다:

| 프리셋 | 백엔드 | 기본 모델 | 준비 사항 |
|---|---|---|---|
| `ollama-qwen3.5` | 로컬 Ollama HTTP | `qwen3.5:9b` | `ollama serve && ollama pull qwen3.5:9b` |
| `ollama-gemma4` | 로컬 Ollama HTTP | `gemma4:e4b` | `ollama serve && ollama pull gemma4:e4b` |
| `mlx-qwen3.5` | Apple Silicon MLX (on-device) | `mlx-community/Qwen3.5-4B-Instruct-4bit` | `pip install -e "pdf_qa_extraction[mlx]"` |
| `mlx-gemma4` | Apple Silicon MLX (on-device) | `mlx-community/gemma-4-e4b-it-4bit` | `pip install -e "pdf_qa_extraction[mlx]"` |

- **`cook-demo` 연동 & 내 PDF 질문**: `make cook-demo`로 GPU 없이 소형 SFT 가중치를 만든 뒤
  `make local-compare PRESET=mlx-gemma4 ARGS="--sft-model runs/cook_demo"`로 RAG vs SFT를 로컬 비교할 수 있습니다.
  내장 코퍼스 단일 질문 비교는 `pdf2llm ask --preset ollama-qwen3.5 --compare-rag -q "..."`,
  사용자 PDF 비교는 `pdf2llm local-compare --preset ollama-qwen3.5 --pdf my_doc.pdf -q "..."`로 실행합니다.
- **Loopback 전용 SSRF 차단**: Ollama 로컬 프리셋과 `--live` 경로는 `localhost` / `127.0.0.0/8` / `::1` 주소만 허용하고
  HTTP 리다이렉트 및 프록시 우회를 차단해 의도치 않은 외부/사설망 egress를 방지합니다. `mlx`는 추론 시 네트워크 호출 없이 온디바이스로 동작합니다([`docs/TRUST_AND_DATA.md`](./docs/TRUST_AND_DATA.md)).
- **A100 커밋 증거와의 엄격한 분리**: 로컬 MLX · Ollama · CPU `cook-demo` 비교 결과는 `runs/local_compare/`에
  **`local_unverified_hardware`** 로 저장됩니다. 커밋된 A100 3-seed 6-arm 기준선(`historical_final/v1/`)과는 완전히 분리되며,
  로컬 프리셋 실행 결과를 A100 실측치로 표기하거나 혼합하지 않습니다.

### ✅ CI 증거 검증 게이트

- [`.github/workflows/test.yml`](.github/workflows/test.yml)이 push/PR마다 **pytest**, `pdf2llm verify-demo`(근거 무결성 + EM/F1=1.0),
  `pdf2llm scan-secrets`, `python scripts/build_evidence_index.py --check`(README 수치↔raw JSON 검증),
  `python -m quantization.v2_report --check-historical`, `python scripts/check_asset_ledger.py --check`,
  클린 venv wheel 설치·실행 검증(`scripts/verify_wheel_install.py`)을 자동 수행합니다.
- 모든 강한 수치·지원 주장은 [`docs/EVIDENCE.md`](pdf_qa_extraction/docs/EVIDENCE.md)에 실행 명령과 raw JSON 포인터로 등록되어 있으며,
  실행 전 기능은 `planned`로만 표기됩니다.

### ↪️ INT4 양자화·vLLM 서빙 트랙 안내 (위임: `tune-shrink-serve`)

활성 **INT4 PTQ/QAT(TorchAO) 및 vLLM 서빙 벤치마크** 개발은 전용 저장소
**[`hyeonsangjeon/tune-shrink-serve`](https://github.com/hyeonsangjeon/tune-shrink-serve)** 로 이관·위임되었습니다.
이 저장소의 [`pdf_qa_extraction/quantization/`](pdf_qa_extraction/quantization/README.md) 디렉터리는
**동결된 KorQuAD 3-way A100 참조 아카이브**(BF16 LoRA A · INT4 PTQ B · INT4 QAT C, 1× A100 80GB, 3 seeds)로 보존되며,
CI 게이트(`python -m quantization.v2_report --check-historical`, `python scripts/build_evidence_index.py --check`)가
원시 JSON과 파생 표의 정합성을 계속 검증합니다.

- 가이드·세부 해석: [`quantization/README.md`](pdf_qa_extraction/quantization/README.md) (관측 순서 **A ≳ C > B**, 동등성 검정 미수행)
- 코드: [`quantization/config.yaml`](pdf_qa_extraction/quantization/config.yaml) ·
  [`v2_pipeline.py`](pdf_qa_extraction/quantization/v2_pipeline.py) ·
  [`v2_run.py`](pdf_qa_extraction/quantization/v2_run.py) ·
  [`v2_bench.py`](pdf_qa_extraction/quantization/v2_bench.py)
- 실행 노트북: [`notebooks/`](pdf_qa_extraction/quantization/notebooks/) (00 base-select · 01 BF16 · 02 INT4 PTQ · 03 INT4 QAT)
- 결과(수치 원본): [`results/three_way_table.json`](pdf_qa_extraction/quantization/results/three_way_table.json)
  (EM/F1/ppl mean±std) · [`results/vllm_throughput.json`](pdf_qa_extraction/quantization/results/vllm_throughput.json)
  (배치 스윕 + TTFT/e2e p50·p99 + clean VRAM)
- 참조 수치(→ JSON 재추적): A_bf16 F1 **94.83 ± 0.19** · C_int4_qat F1 **94.82 ± 0.11** · B_int4_ptq F1
  **94.19 ± 0.23**; clean 가중치 VRAM bf16 **15.27 GiB** vs int4 **6.05 GiB**(2.65× 절감). TTFT는 오프라인
  `max_tokens=1` 벽시계 **proxy**(온라인 streaming TTFT 아님).

> ⚠️ **교차 비교 금지**: KorQuAD 양자화 트랙(`quantization/`)과 PDF-native RAG vs SFT 트랙(`workflows/pdf_native_post_training/`)은
> **다른 데이터셋·다른 벤치마크**입니다(KorQuAD vs 합성 금융 PDF 코퍼스). 두 트랙의 수치를 서로 비교하지 마세요.

## 📚 주요 기능

- **경량 PDF 추출**: Unstructured 라이브러리로 텍스트/표/이미지 추출 (CPU 슬림 이미지 `:latest` ~2GB, 레이아웃+표를 GPU로 가속하는 `:latest-gpu` ~8GB는 선택)
- **Q&A 자동 생성 (멀티 공급자)**: Azure AI Foundry(Azure OpenAI · Foundry Agent), OpenAI, Amazon Bedrock Claude, **로컬 Ollama**(자격 증명 불필요) 중 환경 변수 하나로 전환. Azure는 **Entra ID 키리스 인증으로 한 번에 기동**(키 없이 `DefaultAzureCredential`). Ollama는 텍스트·비전 모델을 **분리 지정**(`OLLAMA_VISION_MODEL`로 `qwen2.5vl`·`minicpm-v`·`llama3.2-vision` 등 멀티모달 태그)
- **출력 언어 고정(드리프트 방지)**: `OUTPUT_LANGUAGE`로 생성 Q&A 언어를 고정 — 기본 `auto`(원문 언어 자동 감지)로 영문 PDF→한국어 답변 같은 드리프트를 차단하고, `korean`/`english`/`japanese` 등으로 강제도 가능. 프롬프트에 언어 락 지시가 주입됨
- **데이터 품질 관리(검증·중복 제거)**: 데이터셋 저장 직전 빈 항목·너무 짧은 응답·질문=답변·모델 거부("제공된 정보로는 알 수 없…")를 제거하고, 정규화 기반 **정확/유사 중복 질문**을 제거. `VALIDATE_QA`·`DEDUP_QA`·`DEDUP_SIMILARITY` 등으로 조절하며 제거 사유 통계를 리포트(웹앱·manifest에 노출)
- **다중 페르소나**: `PERSONA`로 교수·소크라테스식 튜터·실무 컨설턴트·기술 면접관·리서치 분석가·파인만(쉬운 설명)·자서전 저자(1인칭·문체 보존) 등 **서로 다른 방식**을 전환해 하나의 PDF로 여러 파인튜닝 데이터셋 생성. 페르소나는 `pdf_qa/personas.yaml` 원장에서 관리하며 `PERSONA_FILE`로 외부 파일 지정 가능
- **GPU 자동 가속(디바이스 인지)**: 실행 시 GPU를 점검해 감지되면 `hi_res` 레이아웃(onnxruntime-gpu)+표 구조(CUDA torch)를 자동으로 GPU에 태우고, CPU에서는 경량 경로 유지
- **클라우드 무관 코어 패키지**: `pdf_qa` 패키지 + 공급자 플러그인 구조로 코드 중복 제거, 런타임별 얇은 진입점
- **단일 공개 이미지**: `ghcr.io/hyeonsangjeon/pdf2llm-tuning-studio/pdf-qa-extractor` 하나로 로컬·Azure ML·SageMaker 실행
- **로컬 데모 웹앱(싱글 노드)**: 같은 이미지에서 `python run_webapp.py` → 브라우저에서 문서 업로드·페르소나 선택. 파이프라인을 **같은 프로세스에서 직접 호출(in-process)** 해 GPU 유무를 자동 감지하며, 미리보기 모드는 클라우드 자격 증명 없이 오프라인으로 동작(병렬 팬아웃은 advanced)
- **아주 쉬운 사용**: 한 줄 함수 API `extract_qa("report.pdf", out="qa.jsonl", provider="ollama")` + 모든 환경변수를 문서화한 원장 `pdf_qa/settings.yaml`(→ `.env.example` 생성/검증: `python -m pdf_qa.settings --check`)
- **차트-문맥 추출 파이프라인**: 차트/도표 PNG를 단독으로 넘기지 않고 **읽기 순서·좌표·이미지 경로**로 각 도표를 주변 절·문단·캡션과 연결해 비전 프롬프트에 문맥을 주입(숫자·라벨은 이미지에서만). 각 이미지 Q&A에 `page·section·figure_index·context_used` 출처 기록
- **폴더 일괄 처리 & Compose**: 레포 루트 `docker-compose.yml`로 웹앱/배치를 CPU·GPU 한 번에 구동, `run_auto.py`가 `INPUT_DIR`→`OUTPUT_DIR`로 파일별 JSONL + `all.qa.jsonl` + `manifest.json`(차트 연결 포함) 생성. 웹앱은 `<문서>.qa.jsonl`·`manifest.json` **서버 다운로드** 제공
- **메모리 효율적 파인튜닝**: Unsloth 최적화와 LoRA 어댑터로 제한된 GPU 환경에서도 대형 모델 학습

## 🏗️ 아키텍처

```
                        PDF 문서
                           │
             ┌─────────────▼──────────────┐
             │  pdf_qa 코어 패키지 (파싱·프롬프트·파이프라인)  │
             │  providers: azure · openai · bedrock · ollama │
             └─────────────┬──────────────┘
                           │  빌드/배포
        ghcr.io/.../pdf-qa-extractor  (공개 경량 컨테이너 이미지 1개)
                 │ pull                              │ pull
        ┌────────▼──── Azure (기본) ──┐     ┌────────▼──── AWS (also) ──┐
        │ Azure ML Command Job        │     │ SageMaker Processing Job  │
        │  └▶ Azure AI Foundry        │     │  └▶ Bedrock Claude        │
        │ Blob · Key Vault · Entra ID │     │ S3 · SSM · IAM            │
        └──────────────┬──────────────┘     └─────────────┬─────────────┘
                       └──────────────┬───────────────────┘
                                      ▼
                          qa_pairs.jsonl (Q&A 데이터셋)
                                      ▼
                     fine_tuning/ (Unsloth + LoRA 파인튜닝)
```

동일한 코드·이미지에서 `LLM_PROVIDER` 환경 변수만 바꾸면 백엔드가 교체됩니다.

## 🔍 프로젝트 구조

```
PDF2LLM-Tuning-Studio/
├── .github/workflows/
│   ├── test.yml             # CI 게이트 (pytest · verify-demo · scan-secrets · 증거/원장 검증 · wheel)
│   └── build-and-push.yml   # GHCR 컨테이너 자동 빌드/푸시 (공개 이미지)
│
├── azure/                   # ☁️ Azure ML + AI Foundry 상류 추출/컴퓨트 자산
│   ├── azureml_job.yml               # Azure ML Command Job 스펙
│   ├── azureml_pdf_qa_extraction.ipynb   # Azure ML 배치 잡 제출 데모
│   ├── foundry_agent_quickstart.ipynb    # Foundry Agent Service 데모
│   └── README.md                     # Azure 설정/실행 가이드
│
├── assets/                  # 공통 리소스
│   ├── images/              # 다이어그램 및 이미지
│   └── utils/               # iam.py(AWS) · ssm.py(AWS) · keyvault.py(Azure)
│
├── pdf_qa_extraction/       # PDF 추출 · RAG vs SFT 워크플로 · 참조 양자화 모듈
│   ├── pdf_qa/              # ⭐ 클라우드 무관 코어 패키지
│   │   ├── config.py · parsing.py · prompts.py · extract.py · pipeline.py · device.py
│   │   ├── api.py           # 🟢 한 줄 함수 API (extract_qa)
│   │   ├── local_presets.py # 🍎 Ollama / Apple Silicon MLX 로컬 프리셋 + loopback SSRF 가드
│   │   ├── layout.py        # 📊 정렬된 레이아웃 + 차트↔문맥 연결
│   │   ├── manifest.py      # 실행 매니페스트 + 도표 연결 요약
│   │   ├── settings.py · settings.yaml   # 🗒️ 환경변수 원장 (.env 생성/검증)
│   │   ├── personas.yaml    # 🎭 페르소나 원장 (YAML, PERSONA_FILE로 외부 지정 가능)
│   │   └── providers/       # ollama · azure_foundry · openai · bedrock (+ base 팩토리)
│   ├── workflows/
│   │   └── pdf_native_post_training/ # 🎯 핵심 트랙: PDF-native RAG(BM25) vs SFT 실측 비교
│   │       ├── ask_demo.py · cook_demo.py · publish_hf.py
│   │       ├── local_compare.py   # Ollama / Apple Silicon MLX 로컬 RAG vs SFT 비교 러너
│   │       └── benchmarks/pdf_native/historical_final/v1/   # 커밋된 A100 3-seed 6-arm 결과
│   ├── quantization/        # ↪️ 동결된 KorQuAD 3-way A100 참조 (활성 개발: tune-shrink-serve)
│   ├── webapp/              # 🖥️ 로컬 데모 웹앱 (FastAPI, in-process 파이프라인)
│   │   ├── app.py           # /api/{personas,device,providers,settings,extract,download}
│   │   └── static/index.html    # 싱글 페이지 UI (GPU/CPU 배지, 페르소나, 차트 연결·다운로드)
│   ├── run_local.py         # 로컬/컨테이너 통합 진입점 (LLM_PROVIDER로 전환)
│   ├── run_auto.py          # 📁 폴더 일괄 처리 (INPUT_DIR→OUTPUT_DIR, JSONL+manifest)
│   ├── run_webapp.py        # 로컬 데모 웹앱 진입점 (uvicorn, 기본 :8000)
│   ├── azureml_job.py       # Azure ML 잡 진입점
│   ├── processing.py        # SageMaker Processing Job 진입점
│   ├── processing_local*.py # (하위호환) Bedrock/OpenAI 로컬 실행 shim
│   ├── pyproject.toml · requirements.txt
│   ├── Dockerfile · Dockerfile_event_eng
│   └── README.md · README_en.md
│
├── docker-compose.yml       # 🐳 웹앱/배치 원커맨드 구동 (CPU·GPU 프로필)
├── .env.example             # 🗒️ settings.yaml 원장에서 생성된 환경변수 예시
│
└── fine_tuning/             # LLM 파인튜닝 모듈
    ├── 01_setup_environment.ipynb
    ├── 02_data_preprocessing_and_analysis.ipynb  # Blob/S3/로컬 데이터 로딩
    ├── 03_train_unsloth_model.ipynb
    └── README.md
```

## 🚀 시작 가이드

### ⚡ 가장 쉬운 방법 (한 줄 / 원커맨드)

```python
# 파이썬 한 줄: PDF → Q&A JSONL (GPU/CPU·페르소나·차트 문맥 자동)
from pdf_qa import extract_qa
extract_qa("report.pdf", out="qa_pairs.jsonl", provider="ollama", persona="feynman")
```

```bash
# 또는 Docker Compose 원커맨드 (레포 루트)
cp .env.example .env                       # 공급자 자격 증명 입력 (Ollama는 불필요)
docker compose up webapp                   # 데모 웹앱 → http://localhost:8000
mkdir -p data/input && cp *.pdf data/input/
docker compose run --rm batch              # 폴더 일괄 처리 → data/output/*.qa.jsonl + manifest.json
# GPU: docker compose --profile gpu up webapp-gpu  /  --profile gpu run --rm batch-gpu
```

> 환경변수는 `pdf_qa/settings.yaml` 원장에서 관리합니다 — `python -m pdf_qa.settings --check azure`로 검증, `--write-env`로 `.env.example` 재생성.

### 0단계: 컨테이너 이미지 준비

공개 GHCR 이미지를 그대로 받거나 직접 빌드합니다.

```bash
# 공개 이미지 pull (권장)
docker pull ghcr.io/hyeonsangjeon/pdf2llm-tuning-studio/pdf-qa-extractor:latest

# 또는 직접 빌드
cd pdf_qa_extraction
docker build -t pdf-qa-extractor -f Dockerfile .
```

### 1단계: PDF 텍스트 및 Q&A 추출

경량 컨테이너에서 PDF의 텍스트/표/이미지를 추출하고 고품질 Q&A 쌍을 생성합니다. 공급자는 `LLM_PROVIDER`로 선택합니다(기본 `azure`).

#### ☁️ Azure (기본 경로)

```bash
# Azure OpenAI (Foundry 모델 배포) 사용
docker run --rm -v $(pwd):/app -w /app --env-file .env \
  ghcr.io/hyeonsangjeon/pdf2llm-tuning-studio/pdf-qa-extractor:latest \
  python run_local.py
```

`.env` 예시(Azure OpenAI):
```bash
LLM_PROVIDER=azure
AZURE_MODE=openai
AZURE_OPENAI_ENDPOINT=https://<res>.openai.azure.com/
AZURE_OPENAI_DEPLOYMENT=gpt-4o
AZURE_OPENAI_API_VERSION=2024-10-21
# 키 대신 Managed Identity/az login 사용 시 API_KEY 생략 → Entra ID로 한 번에 기동
PDF_PATH=data/fsi_data.pdf
DOMAIN=International Finance
NUM_QUESTIONS=5
NUM_IMG_QUESTIONS=1
# hi_res 레이아웃 모델 선택(=unstructured의 hi_res_model_name): yolox(기본)·detectron2_onnx 등
TABLE_MODEL=yolox
```

- **Azure ML 배치 잡**으로 실행: [`azure/README.md`](./azure/README.md), `azure/azureml_job.yml`, `azure/azureml_pdf_qa_extraction.ipynb`
- **Foundry Agent Service**(교수 페르소나 에이전트)로 생성: `azure/foundry_agent_quickstart.ipynb` (`AZURE_MODE=agent`)

#### 🖥️ 로컬 Ollama (also supported, 자격 증명 불필요)

```bash
# 로컬에서 Ollama 서버를 띄우고 모델을 받은 뒤(예: ollama pull llama3.1)
LLM_PROVIDER=ollama OLLAMA_MODEL=llama3.1 \
  OLLAMA_BASE_URL=http://localhost:11434 python run_local.py

# 차트/도표를 읽으려면 멀티모달 태그를 따로 지정 (텍스트=llama3.1, 비전=qwen2.5vl)
LLM_PROVIDER=ollama OLLAMA_MODEL=llama3.1 \
  OLLAMA_VISION_MODEL=qwen2.5vl python run_local.py   # 대안: minicpm-v, llama3.2-vision, llava
```

> **비전 태그 선택**: 한국어·차트·표 OCR에는 `qwen2.5vl`·`minicpm-v`가 강하고, `llama3.2-vision`·`llava`도 지원됩니다. `OLLAMA_VISION_MODEL`을 비우면 `OLLAMA_MODEL`을 그대로 재사용합니다.
> **참고**: `MAI`(MAI-DS-R1)는 **텍스트 전용**이며 Ollama 라이브러리에 없습니다(멀티모달 아님) — 텍스트 추론은 Azure Foundry로 사용하세요.

#### 🟧 AWS (also supported)

```bash
# AWS Bedrock 사용
LLM_PROVIDER=bedrock docker run --rm -v $(pwd):/app -w /app --env-file .env \
  ghcr.io/hyeonsangjeon/pdf2llm-tuning-studio/pdf-qa-extractor:latest \
  python run_local.py
```

SageMaker Processing 배치 잡 실행은 [PDF Q&A 추출 가이드](./pdf_qa_extraction/README.md)와 `sagemaker_processingjob_pdf_qa_extraction.ipynb`를 참조하세요.

#### 🖥️ 로컬 데모 웹앱 (싱글 노드)

CLI 대신 브라우저로 체험하려면 같은 이미지에서 웹앱을 띄웁니다. 문서를 올리고 페르소나를 고른 뒤 실행하면 **호스트 GPU 유무를 자동 감지**합니다. 미리보기 모드는 자격 증명 없이 오프라인으로 추출·페르소나 프롬프트를 보여주고, 전체 모드는 선택한 공급자로 Q&A까지 생성합니다(자세한 내용은 [PDF Q&A 추출 가이드](./pdf_qa_extraction/README.md)의 "로컬 데모 웹앱" 절 참조).

![PDF2LLM 로컬 데모 웹앱 — 미리보기 예시](assets/images/webapp-demo.png)

```bash
# http://localhost:8000 접속 (GPU 호스트는 --gpus all 추가)
docker run --rm -p 8000:8000 --env-file .env \
  ghcr.io/hyeonsangjeon/pdf2llm-tuning-studio/pdf-qa-extractor:latest \
  python run_webapp.py
```

> 처리 방식은 두 가지 중 선택합니다 — **단일 노드·인프로세스**(기본 `WORKERS=1`, GPU 데모 권장)와 **멀티 프로세스**(`WORKERS=N`, CPU 동시성↑). 파일 없이도 UI의 **📄 샘플 문서로 시도**로 번들 PDF를 바로 미리볼 수 있습니다.

### 2단계: 데이터 전처리 및 분석

생성된 Q&A 데이터를 파인튜닝에 적합한 형식으로 변환합니다. `fine_tuning/02_data_preprocessing_and_analysis.ipynb`에서 진행하며, 입력 데이터는 **Azure Blob / AWS S3 / 로컬**에서 로드할 수 있습니다(`DATA_SOURCE` 환경 변수).

- 데이터 품질 검증(중복/짧은 응답 제거), 통계 분석/시각화, 학습·검증 분할, 학습 포맷 변환

### 3단계: LLM 파인튜닝

Unsloth와 LoRA 어댑터로 메모리 효율적 파인튜닝을 수행합니다. `fine_tuning/03_train_unsloth_model.ipynb`에서 진행하며, Azure ML Compute 또는 AWS/온프레미스 GPU 어디서든 동작합니다. 자세한 내용은 [LLM 파인튜닝 가이드](./fine_tuning/README.md)를 참조하세요.

## 🔀 공급자 전환 (상류 PDF→Q&A 추출 엔진)

| 목표 | `LLM_PROVIDER` | 추가 설정 |
|---|---|---|
| 로컬 Ollama (자격 증명 불필요) | `ollama` | `OLLAMA_MODEL`, `OLLAMA_BASE_URL` (선택 `OLLAMA_VISION_MODEL`) |
| Azure OpenAI | `azure` | `AZURE_MODE=openai`, `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_DEPLOYMENT` |
| Azure AI Foundry Agent | `azure` | `AZURE_MODE=agent`, `AZURE_AI_PROJECT_ENDPOINT`, `AZURE_AI_AGENT_MODEL` |
| OpenAI 직접 | `openai` | `OPENAI_API_KEY` |
| AWS Bedrock | `bedrock` | AWS 자격증명 / SageMaker 실행 역할, `MODEL_ID` |

## 💡 기술 스택

- **RAG vs SFT 비교 · 로컬 추론**: BM25 검색, `transformers` / PyTorch, Apple Silicon **MLX**(`mlx-lm`), **Ollama**(`Qwen3.5` · `Gemma 4`)
- **상류 Q&A 생성 (멀티 공급자)**: 로컬 Ollama, Azure AI Foundry(Azure OpenAI · Foundry Agent Service), Amazon Bedrock Claude, OpenAI(GPT-4o 등)
- **클라우드 오케스트레이션 (선택)**: Azure Machine Learning (Command Job), Amazon SageMaker Processing
- **컨테이너/레지스트리**: Docker, GitHub Container Registry(GHCR, 공개)
- **PDF 추출**: Unstructured, PyMuPDF, CUDA
- **모델 파인튜닝**: Unsloth, PyTorch, LoRA
- **지원 모델**: Qwen(Qwen3 / Qwen3.5), Gemma(Gemma 4), Llama, Mistral 등 오픈소스 LLM

## 📊 성능 및 요구사항

### 하드웨어 요구사항
- **PDF 추출**: CPU (경량 슬림 이미지, 스캔 문서 레이아웃/OCR 가속용 GPU는 선택)
- **파인튜닝**: 최소 8GB VRAM (16GB+ 권장)

### 최적화 팁
1. **PDF 처리**: 대용량 PDF(100MB+)는 분할 처리, `batch_size`로 메모리 조절
2. **모델 파인튜닝**: 4비트 양자화로 메모리 75% 감소, `gradient_checkpointing="unsloth"`로 추가 30% VRAM 절약

## 🔗 확장 가능성
- **추가 모델 지원**: 새로운 오픈소스 LLM 적용
- **다국어 지원**: 다양한 언어 문서 처리
- **Azure ML / SageMaker 통합**: 대규모 병렬 파인튜닝·추론
- **RAG 시스템 구축**: 문서 임베딩으로 검색 증강 생성

---

> 각 모듈에 대한 자세한 정보는 해당 디렉토리의 README를 참조하세요:
> - [Azure ML + Foundry 가이드](./azure/README.md)
> - [PDF Q&A 추출 가이드](./pdf_qa_extraction/README.md)
> - [LLM 파인튜닝 가이드](./fine_tuning/README.md)

## 🔐 보안 · 데이터 · 라이선스

- [`SECURITY.md`](./SECURITY.md) — 취약점 신고 경로, 지원 버전, 공개 정책
- [`docs/TRUST_AND_DATA.md`](./docs/TRUST_AND_DATA.md) — 런타임 신뢰 경계(로컬 단일 노드 데모),
  업로드 제한(크기·`%PDF-` 서명·메모리 바운드), provider egress, PII 게이트, 보존/텔레메트리, 위협 모델
- [`docs/DATA_AND_LICENSES.md`](./docs/DATA_AND_LICENSES.md) — 데이터셋·모델·샘플 PDF의 출처와
  라이선스(루트 MIT는 **코드에만** 적용), known unknowns

> 이 프로젝트는 인증·테넌트 격리·컴플라이언스 인증이 **없는** 로컬 단일 노드 데모입니다 —
> 지원/미지원 위협 경계는 위 문서에 명시되어 있습니다.

## 📚 참고 자료

- [Azure AI Foundry Documentation](https://learn.microsoft.com/azure/ai-foundry/)
- [Azure AI Foundry Agent Service](https://learn.microsoft.com/azure/ai-services/agents/)
- [Azure Machine Learning Documentation](https://learn.microsoft.com/azure/machine-learning/)
- [Unsloth: Accelerating LLM Fine-tuning](https://github.com/unslothai/unsloth)
- [Unstructured: Open-source PDF extraction](https://github.com/Unstructured-IO/unstructured)
- [Amazon Bedrock Documentation](https://docs.aws.amazon.com/bedrock/)
- [OpenAI Platform Documentation](https://platform.openai.com/docs)
- [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)
- [Llama 3: Open Foundation and Fine-Tuned Chat Models](https://ai.meta.com/llama/)
- [teddylee777: LangChain 한국어 튜토리얼](https://github.com/teddylee777/langchain-kr)
