# Web Agent | 웹페이지에서 다음 행동 예측하기

웹페이지의 HTML, 사용자의 목표, 이전 행동을 바탕으로 **어떤 요소에 어떤 행동을 하고 어떤 값을 넣을지** 예측하는 경진대회 프로젝트입니다.

> **핵심 질문**　정답이 후보 목록에서 빠졌을 때와 모델이 후보를 잘못 골랐을 때를 어떻게 구분할 수 있을까?

대회에서는 **DeBERTa·BGE로 후보를 좁히고 Llama 3·WebLlama로 행동을 생성하는 방식**을 실험했습니다. 이후 후보 검색 성능만 따로 측정할 수 있도록 경량 모델을 구현했습니다. 이 모델은 학습에 쓰지 않은 16개 사이트에서 **Recall@5 78.38%**를 기록했습니다.

[전체 실험 지도](#전체-실험-지도) · [평가 결과](#평가-결과) · [실패 분석](#실패-분석) · [실행 방법](#실행-방법)

## 한 번의 행동을 예측하는 과정

사용자가 “출발지는 서울, 도착지는 Oslo로 설정해 줘”라고 요청했고, 이력에는 이미 서울을 입력한 기록이 있다고 가정합니다. 다음 단계에서는 출발지와 도착지 중 **아직 입력하지 않은 필드**를 찾아야 합니다.

| 단계 | 처리 내용 | 예시 |
|---|---|---|
| 문맥 구성 | 목표와 이력에서 남은 작업을 추출 | 도착지에 Oslo 입력 |
| 후보 검색 | 요소의 태그·텍스트·속성을 비교해 순위 결정 | 1번 출발지 · 2번 도착지 · 3번 검색 |
| 행동 생성 | 후보 번호와 행동, 필요한 값을 생성 | `{"uid":2,"op":"TYPE","value":"Oslo"}` |
| 응답 검증 | 번호를 원래 ID로 복원하고 필수 값 확인 | `{"target_id":"arrival","op":"TYPE","value":"Oslo"}` |

`CLICK`은 요소를 클릭하고, `TYPE`은 값을 입력하며, `SELECT`는 옵션을 선택합니다. [응답 검증 코드](src/inference/index.js)는 목록 밖의 번호, 알 수 없는 행동, 값이 비어 있는 입력·선택 요청을 거부합니다.

## 전체 실험 지도

세 가지 질문을 중심으로 [대회 노트북 11개](notebooks/original_experiments/)를 정리했습니다. 번호는 파일을 찾기 위한 표식입니다. 여러 버전의 실험이 있어 순서대로 실행하면 하나의 모델이 완성되는 구조는 아닙니다.

### 1. 긴 페이지에서 필요한 요소를 어떻게 찾을까?

| 노트북 | 실험 내용 |
|---|---|
| [01 · 표본 추출과 Llama 3](notebooks/original_experiments/01_sampling_and_llama_baseline.ipynb) | 사이트별로 표본을 추출하고 4비트 Llama 3 8B에 LoRA를 적용해 초기 학습 데이터를 구성했습니다. |
| [02 · 질의와 제목 생성](notebooks/original_experiments/02_generate_queries_and_titles.ipynb) | GPT 배치 요청으로 다음 행동을 설명하는 질의를 만들고, HTML과 후보 텍스트에서 누락된 페이지 제목을 보완했습니다. |
| [03 · DeBERTa와 BGE](notebooks/original_experiments/03_deberta_bge_ranking_and_llama.ipynb) | DeBERTa와 BGE 재정렬 모델에 목표·이력과 후보를 함께 입력했습니다. 정답당 오답 14개를 구성하는 설정과 상위 3개·5개 후보 추출을 실험했습니다. |
| [04 · 프롬프트 점검](notebooks/original_experiments/04_inspect_agent_prompt.ipynb) | 후보를 태그와 속성이 드러나는 트리 형태로 바꾸고, 추정 행동에 맞춰 필터링한 프롬프트를 샘플 한 건으로 점검했습니다. |

### 2. 모델이 올바른 요소와 행동을 출력하도록 어떻게 학습할까?

| 노트북 | 실험 내용 |
|---|---|
| [05 · SFT와 정책 학습](notebooks/original_experiments/05_llama_sft_and_policy_experiments.ipynb) | 지도 미세조정(SFT)용 예제를 만들고, 출력 형식과 정답 일치 여부를 보상에 반영하는 정책 학습 코드를 작성했습니다. HIMPO·DAPO 관련 동적 표본 선별과 정책 경사 계산을 포함합니다. |
| [06 · Unsloth와 파싱](notebooks/original_experiments/06_unsloth_training_and_parsing.ipynb) | Unsloth로 Llama 3를 미세조정하고, 생성 문장에서 행동·대상·값을 추출하는 파서를 비교했습니다. |
| [07 · WebLlama 미세조정](notebooks/original_experiments/07_webllama_finetuning.ipynb) | WebLlama의 대화 형식에 맞춰 이력을 변환했습니다. 긴 요소 ID를 짧은 번호로 치환하고, 프롬프트 마스킹과 출력 토큰별 손실 가중치를 실험했습니다. |
| [08 · Top-5와 DPO](notebooks/original_experiments/08_top5_training_and_title_recovery.ipynb) | 정답이 상위 5개에 있는 학습 예제를 선별했습니다. SFT와 선호 응답을 비교하는 DPO 학습 코드, 누락된 제목과 작업 문맥을 복원하는 실험이 함께 있습니다. |

### 3. 대량 추론에서 오류와 API 호출을 어떻게 줄일까?

| 노트북 | 실험 내용 |
|---|---|
| [09 · WebLlama와 Gemini](notebooks/original_experiments/09_webllama_and_gemini_inference.ipynb) | WebLlama 배치 추론과 Gemini 온라인·배치 요청을 구성하고 후보별 임시 ID를 부여했습니다. |
| [10 · 규칙 기반 예측과 Claude](notebooks/original_experiments/10_rules_and_claude_inference.ipynb) | 규칙의 신뢰도가 0.85 이상이면 모델 호출을 건너뛰고, 나머지는 행동별 프롬프트로 Claude에 요청하도록 구성했습니다. |
| [11 · 실행 기록](notebooks/original_experiments/11_archived_outputs_only.ipynb) | 원본에 소스 코드가 남아 있지 않아 환경 로그와 템플릿 오류 기록만 보존했습니다. |

[실험 설계 상세](docs/architecture.md) · [후보 정제와 ID 복원 예제](notebooks/01_candidates.ipynb) · [WebLlama 가중 손실 예제](notebooks/02_weighted_loss.ipynb)

## 평가 결과

### 대회 실험 기록

원본 학습 데이터는 **10,307건**으로 CLICK 5,731건, TYPE 2,655건, SELECT 1,921건입니다. 테스트 데이터 4,417건에는 정답이 없습니다.

[08번 노트북](notebooks/original_experiments/08_top5_training_and_title_recovery.ipynb)의 실행 기록에서는 정답 요소가 상위 5개에 포함된 **9,952건**을 학습에 남기고 **355건**을 제외했습니다. 이 방식은 모델이 주어진 후보 안에서 답할 수 있게 하지만, 검색에 실패한 사례가 학습 표본에서 빠집니다. 따라서 이 수치는 학습 데이터 선별 기록으로만 해석했습니다.

대회 공식 점수와 LLM별 최종 행동 정확도를 같은 조건에서 비교할 기록은 부족합니다. 아래 평가는 별도로 구현한 경량 검색 모델에 한정합니다.

### 사이트를 분리한 후보 검색 평가

**Recall@K**는 정답 요소가 상위 K개에 들어간 요청의 비율입니다. 같은 사이트가 양쪽에 섞이지 않도록 81개 사이트 9,396건을 학습에, 16개 사이트 911건을 검증에 사용했습니다.

| 순위 결정 방식 | Recall@1 | Recall@5 | 상위 5개 적중 |
|---|---:|---:|---:|
| 입력 순서 유지 | 7.57% | 34.36% | 313 / 911 |
| 목표와 후보의 단어 일치도 | 17.67% | 47.31% | 431 / 911 |
| **평균 퍼셉트론** | **43.36%** | **78.38%** | **714 / 911** |

목표와 후보의 단어 일치도에 최근 행동 이력과 HTML 태그를 더하고 가중치를 학습했습니다. 단어 일치도만 사용했을 때보다 **283건을 더 찾아 Recall@5가 31.07%p 상승**했습니다. 단일 분할 결과이므로 사이트 구성이 달라질 때의 변동은 추가 검증이 필요합니다.

[평가 방법](results/metrics.md) · [특징 추출](src/reranker/index.js) · [순위 학습](src/training/index.js) · [평가 코드](src/evaluation/run.js) · [설정](configs/default.json)

## 실패 분석

**후보를 더 잘 찾아야 하는 경우와 후보 중에서 더 잘 골라야 하는 경우를 나눴습니다.** 검증 911건 중 395건은 정답이 1위였고, 319건은 2~5위였습니다. 남은 197건은 상위 5개 밖에 있어 후속 모델에 이 목록만 전달하면 복구할 수 없습니다.

| 관찰한 문제 | 다음에 검증할 개선안 |
|---|---|
| CLICK에서 677건 중 150건을 놓쳐 전체 누락의 약 76%를 차지했습니다. | 같은 이름의 버튼을 구분할 수 있도록 상위 영역의 제목과 비활성 상태를 추가합니다. |
| SELECT는 92건 중 46건만 상위 5개에 들었습니다. TYPE은 142건 중 141건이었습니다. | 선택 필드에 연결된 레이블과 옵션 텍스트를 추가해 행동별 검색률을 비교합니다. |
| 별도 제출 실험 하나는 4,417건 모두 CLICK으로 기록됐고, 다른 실험은 TYPE·SELECT의 값이 1,816건 비었습니다. | 생성 원문과 파싱 결과를 짝지어 저장하고, 생성 오류와 파싱 실패를 구분합니다. |

[오류 분석 상세](results/error_analysis.md)

## 실행 방법

### 경량 모델과 테스트

Node.js 24에서 저장소 최상위 폴더를 열고 실행합니다. 기본 예제에는 API 키나 GPU가 필요 없습니다.

```sh
node --test
node src/evaluation/run.js
```

[합성 예제](data/demo.json) 6건 중 4건으로 학습하고 2건으로 평가합니다. 실행 확인용이므로 위 성능표와 다른 값이 출력됩니다.

<details>
<summary><strong>원본 데이터로 검색 성능표 재현하기</strong></summary>

이용 권한이 있는 원본 학습 CSV를 [데이터 형식](data/README.md)에 맞춰 아래 경로에 둡니다.

```sh
node src/evaluation/run.js data/private/train_raw.csv
```

기본 설정의 예상 출력입니다.

```text
model n hits@1 hits@5 recall@1 recall@5
order 911 69 313 7.57% 34.36%
overlap 911 161 431 17.67% 47.31%
perceptron 911 395 714 43.36% 78.38%
```

</details>

### Python 예제와 대회 노트북

두 개의 독립 예제는 Python 3.11 가상환경에서 다음 명령으로 열 수 있습니다.

```sh
python -m pip install -r requirements.txt
jupyter lab
```

> [!IMPORTANT]
> **대회 노트북은 당시 Colab 실험 기록입니다.** 원래 경로와 파일명을 유지했고, 인증 정보와 일부 출력을 정리했습니다. 원본 CSV, 중간 데이터, 모델 가중치는 저장소에 포함하지 않았습니다. `requirements.txt`는 독립 예제용이며 대회 실험에는 셀별 의존성과 GPU 설정이 추가로 필요합니다.
>
> 일부 셀은 유료 API 요청이나 학습 작업을 시작합니다. 실행할 셀을 먼저 확인하고 필요한 환경변수(`OPENAI_API_KEY`, `HF_TOKEN`, `GOOGLE_CLOUD_PROJECT`, `GCS_BUCKET_NAME`)를 설정하세요. `REPLACE_BATCH_ID_*`는 본인의 작업 ID로 교체합니다.
