# Web Agent | 웹페이지에서 다음 행동 예측하기

사용자의 목표와 이전 행동, 현재 화면의 HTML을 보고 **어디에**(`target_id`), **무슨 행동을**(`op`), **어떤 값으로**(`value`) 수행할지 예측하는 경진대회 프로젝트입니다.

실험의 출발점은 **세 필드를 한 번에 생성하는 편이 나을까, 요소를 먼저 찾고 행동을 결정하는 편이 나을까?**였습니다. 같은 문제를 DeBERTa와 Llama의 역할 분담, 상위 후보를 이용한 재선택, WebLlama의 단일 응답 생성으로 풀어 봤습니다. 이후 프롬프트와 학습 목표를 바꿔 가며 잘못된 요소 선택과 값 추출 오류를 줄이는 방법을 탐색했습니다.

[세 가지 예측 방식](#세-가지-예측-방식) · [Mind2Web 코드 비교](#mind2web-코드-활용과-변경점) · [프롬프트 실험](#프롬프트-실험) · [SFT와 강화학습](#sft와-강화학습) · [전체 실험 지도](#전체-실험-지도) · [평가 결과](#평가-결과) · [실행 방법](#실행-방법)

## 세 가지 예측 방식

예를 들어 “출발지는 서울, 도착지는 Oslo로 설정해 줘”라는 요청에서 서울은 이미 입력한 상태입니다. 다음 행동의 정답은 `{"op":"TYPE","value":"Oslo","target_id":"arrival"}`입니다. 이때 **도착지 입력란을 누가, 언제 결정하는지**가 세 방식의 차이입니다.

| 방식 | 대상 선택 | 모델이 한 번에 출력하는 내용 | 확인하려는 문제 |
|---|---|---|---|
| [① DeBERTa → Llama](notebooks/original_experiments/03_deberta_bge_ranking_and_llama.ipynb) | 재정렬 모델이 ID를 먼저 확정 | Llama가 `op`, `value` 생성 | 대상을 고정하면 값 추출에 집중할 수 있을까? |
| [② 상위 후보 → Llama](notebooks/original_experiments/03_deberta_bge_ranking_and_llama.ipynb) | DeBERTa 또는 BGE가 후보를 압축하고 Llama가 재선택 | `op`, `value`, 후보 안의 `target_id` | 검색 1위가 틀려도 다른 후보에서 정답을 찾을 수 있을까? |
| [③ WebLlama 동시 예측](notebooks/original_experiments/07_webllama_finetuning.ipynb) | WebLlama가 제공된 목록에서 직접 선택 | 함수 호출 하나에 행동·값·요소 번호를 함께 표현 | 세 필드를 서로 일관되게 생성할 수 있을까? |

### 대상을 먼저 고정한 뒤 행동 생성하기

DeBERTa 교차 인코더로 작업 문맥과 각 요소의 관련성을 계산합니다. 두 번째 단계에서는 저장된 예측 ID를 행별로 읽고, 해당 요소의 태그·텍스트·속성을 찾아 Llama에 전달합니다. Llama의 출력은 `{"op":"TYPE","value":"Oslo"}`로 제한하고, 앞서 정한 ID와 결합합니다.

이 구조에서는 첫 단계가 출발지 입력란을 고르면 두 번째 단계가 ID를 바꿀 수 없습니다. 그래서 **후보 3개 또는 5개를 남겨 두고 Llama가 행동과 값을 판단한 뒤 대상까지 다시 선택**하는 방식도 실험했습니다.

### Hugging Face의 WebLlama로 세 필드 함께 생성하기

Hugging Face의 [McGill-NLP/Llama-3-8B-Web](https://huggingface.co/McGill-NLP/Llama-3-8B-Web)을 불러와 WebLINX 대화 형식에 맞춰 작업 이력과 후보를 변환했습니다. 긴 요소 ID는 요청별로 짧은 번호로 바꿨습니다. 아래는 도착지에 2번을 부여한 예시입니다.

```text
[uid="1"] input "출발지"
[uid="2"] input "도착지"
[uid="3"] button "검색"

text_input(text="Oslo", uid="2")
```

파서는 함수명 `text_input`을 `TYPE`으로, `text`를 `value`로 해석하고 2번을 원래 ID인 `arrival`로 복원합니다. 클릭은 `click(uid="3")`, 선택은 `change(value="Economy", uid="4")`처럼 표현했습니다. 실험 버전에 따라 번호 필드에 `uid` 또는 `idx`를 사용했습니다.

[07번 미세조정 실험](notebooks/original_experiments/07_webllama_finetuning.ipynb)에서는 프롬프트를 손실 계산에서 제외하고, 숫자 토큰의 가중치를 높이는 방법도 시도했습니다. 이 설정은 ID 외에 날짜나 금액 속 숫자에도 적용될 수 있습니다. [09번 배치 추론](notebooks/original_experiments/09_webllama_and_gemini_inference.ipynb)에서는 WebLlama에 계획 한 문장과 행동 JSON을 생성하도록 요청했습니다.

## Mind2Web 코드 활용과 변경점

[OSU NLP Group의 Mind2Web](https://github.com/OSU-NLP-Group/Mind2Web) 웹 에이전트 코드를 참고해 **후보 검색과 행동 예측을 두 단계로 나누는 구조**를 경진대회 데이터에 적용했습니다. 가장 크게 바꾼 부분은 두 모델 사이에 전달하는 정보입니다. 후보 목록을 넘기는 방식과 **이미 선택한 요소 하나만 넘기는 방식**을 모두 구현했습니다.

| 비교 지점 | Mind2Web 원본 구현 | 경진대회에서 바꾼 부분 |
|---|---|---|
| 후보 표현 | [`format_candidate`](https://github.com/OSU-NLP-Group/Mind2Web/blob/main/src/candidate_generation/dataloader.py#L19-L42)가 `backend_node_id`를 기준으로 DOM을 잘라 상위 경로와 대상 하위 트리를 표현 | CSV의 `candidate_elements`에서 `candidate_id`로 요소를 찾고 태그·텍스트·속성·설명을 문자열로 구성 |
| 문맥과 후보 비교 | [후보 학습 데이터](https://github.com/OSU-NLP-Group/Mind2Web/blob/main/src/candidate_generation/dataloader.py#L44-L70)에서 목표와 최근 행동 3개를 후보와 짝지어 [CrossEncoder](https://github.com/OSU-NLP-Group/Mind2Web/blob/main/src/candidate_generation/train.py)로 관련성 학습 | 목표와 이력에 다음 행동을 요약한 `next_action_query`를 추가하고 DeBERTa와 BGE로 후보를 재정렬 |
| 오답 구성 | 정답·오답 후보 목록에서 각각 무작위 표본 추출 | 정답과 태그가 같거나 단어가 겹치는 요소를 우선 모으고 BM25 점수와 무작위 추출을 조합 |
| 행동 출력 | [생성형과 객관식 입력](https://github.com/OSU-NLP-Group/Mind2Web/blob/main/src/action_prediction/dataloader.py#L19-L119) 모두 행동 모델이 대상 요소까지 선택하며, 정답 후보가 없다는 응답도 허용 | 상위 후보에서 Llama가 다시 고르는 방식과 ID를 고정하고 `op`·`value`만 JSON으로 받는 방식을 분리 |

### 같은 화면에서 두 방식은 어떻게 달라질까?

도착지와 출발지가 모두 입력란이면 태그만으로는 둘을 구분하기 어렵습니다. 이 문제를 [03번 노트북](notebooks/original_experiments/03_deberta_bge_ranking_and_llama.ipynb)에서 학습 데이터와 추론 단계로 나눠 다뤘습니다.

1. **비슷한 오답을 학습에 포함했습니다.** DeBERTa용 `prepare_train_examples`의 한 버전은 같은 페이지에서 후보를 최대 30개 뽑아 BM25로 정렬합니다. 상위 최대 6개와 2위 이하에서 무작위로 최대 2개를 뽑고, 전체 후보 풀에서 쉬운 오답을 최대 2개 추가합니다. 두 추출 범위가 겹쳐 같은 오답이 다시 선택될 수 있습니다.
2. **후보를 남기는 실험에서는** `append_top_candidates_to_csv`로 점수순 후보를 저장했습니다. Llama에는 행동과 값을 먼저 판단하고 제시된 ID 안에서만 고르도록 지시했습니다. 도착지가 2위여도 목록에 남아 있다면 선택할 수 있습니다.
3. **ID를 고정하는 실험에서는** 1단계 결과 CSV를 행 ID로 조회해 대상 요소 하나만 Llama에 전달했습니다. `llama3_mind2web_lora`는 JSON 출력만 요구했고, `llama3_mind2web_final_strategy_ver2`는 TYPE 값은 요청문에서, SELECT 값은 요소에서 찾도록 지시했습니다. 두 번째 버전의 검증 분기는 불일치를 검사하지만 자동 보정은 구현하지 않았습니다.

두 방식의 차이를 검증하려면 동일한 후보 점수와 검증셋에서 **검색 1위가 틀렸을 때 Llama가 복구한 건수**와 **1위가 맞았는데 재선택으로 틀린 건수**를 함께 집계해야 합니다. 기존 기록만으로 어느 방식이 더 정확했는지는 판단하기 어렵습니다.

> **출처와 비교 범위**　원본 링크는 Mind2Web의 `main` 브랜치입니다. 실험 당시 사용한 커밋과 수정 이력은 남아 있지 않아, 위 비교는 현재 확인 가능한 함수와 데이터 흐름을 기준으로 작성했습니다. WebLlama와 HIMPO는 별도 실험입니다.

## 프롬프트 실험

아래는 노트북에 작성한 지시문을 목적별로 요약한 것입니다. 각 행의 링크에서 실제 입력 템플릿과 출력 형식을 확인할 수 있습니다.

| 실험 | 프롬프트에서 바꾼 부분 | 겨냥한 오류 |
|---|---|---|
| [기본 JSON 출력](notebooks/original_experiments/06_unsloth_training_and_parsing.ipynb) | 목표·이력·후보와 정답 예시를 주고 세 필드를 JSON으로 출력하도록 지정 | 설명문이 섞여 파싱 실패 |
| [값의 출처 지정](notebooks/original_experiments/03_deberta_bge_ranking_and_llama.ipynb) | 대상이 고정된 상태에서 단순 JSON 지시와 행동별 추출 규칙을 비교. TYPE은 사용자 요청에서, SELECT는 요소의 속성·텍스트에서 추출 | 예시 값 복사, 화면에 없는 선택지 생성 |
| [ReAct 형식](notebooks/original_experiments/03_deberta_bge_ranking_and_llama.ipynb) | `[Thought]`와 `[Action]`을 분리하고 행동·값을 먼저 결정한 다음 제시된 후보 ID만 선택하도록 제한 | 존재하지 않는 ID 생성 |
| [상태 추적과 후보 트리](notebooks/original_experiments/05_llama_sft_and_policy_experiments.ipynb) | 페이지 제목, 현재 작업 단계, 완료한 필드와 이력을 제공하고 태그별 가능한 행동을 트리로 표시 | 입력한 필드에 같은 작업 반복 |
| [단계별 교차 검증](notebooks/original_experiments/04_inspect_agent_prompt.ipynb) | 목표와 이력 분석 → 다음 단계 결정 → 후보 탐색 → 선택한 요소의 태그·속성과 행동의 호환성 확인 | 이름이 비슷한 요소를 혼동 |
| [예시 기반 함수 호출](notebooks/original_experiments/07_webllama_finetuning.ipynb) | 기부자 입력과 메뉴 게시 사례로 `text_input`과 `click`의 사용법을 보여 주고 후보 번호 범위를 명시 | 함수 인자와 후보 번호 혼동 |
| [계획과 행동 분리](notebooks/original_experiments/08_top5_training_and_title_recovery.ipynb) | `<plan>`에 바로 다음 행동 한 문장, `<act>`에 세 필드의 JSON을 작성 | 여러 단계를 한 응답에서 실행하려는 문제 |
| [행동별 전용 지시](notebooks/original_experiments/10_rules_and_claude_inference.ipynb) | TYPE은 필드명, SELECT는 옵션 일치, CLICK은 동사·역할을 우선하고 완료된 요소는 제외 | 이미 완료한 필드를 다시 선택 |

## SFT와 강화학습

[05번 노트북](notebooks/original_experiments/05_llama_sft_and_policy_experiments.ipynb)에서 **SFT → HIMPO Round 1 → Round 2** 순서로 학습을 이어 가는 실험을 구성했습니다. RLHF에서 착안해 보상으로 생성 정책을 조정해 본 시도입니다. 실제 보상은 모델의 출력 확률과 정답 데이터로 계산했습니다. 사람의 평가를 수집해 별도 보상 모델을 학습하는 단계는 포함하지 않았습니다.

| 단계 | 학습 신호와 구현 | 목적 |
|---|---|---|
| **SFT** | Llama 3 8B Instruct에 정답 행동을 바탕으로 만든 `<think>` → `<plan>` → `<act>` 형식의 학습 예제를 제공 | 정책 학습을 시작하기 전에 응답 구조와 후보 번호 사용법을 익히기 |
| **HIMPO Round 1** | SFT 체크포인트에서 시작. 마지막 버전에서는 형식 위반 −0.5점, 형식이 맞지만 오답이면 0점, 세 필드가 모두 맞으면 1점 | 출력 형식 오류와 내용 오류를 구분 |
| **HIMPO Round 2** | Round 1 체크포인트를 다시 불러와 `op`·`value`·`target_id`가 모두 일치하면 1점, 하나라도 틀리면 0점 | 형식 오류에 대한 별도 감점을 없애고 행동 전체의 일치 여부로 평가 |

**보상 설계를 어떻게 바꿨나?** 초기 구현은 형식이 맞으면 기본 0.1점에 모델의 확신도를 더했습니다. 이 방식은 잘못된 입력란을 확신에 차서 골라도 점수를 받을 수 있습니다. 마지막 Round 1 코드에서는 확신도 보상을 주석 처리하고 정답과 직접 비교했습니다. Round 2에서는 형식 위반과 대상 선택 실패를 모두 0점으로 처리했습니다. 배치 평균 대비 상대 보상을 계산해 생성 토큰의 로그 확률을 조정하는 정책 경사 학습을 시도했습니다.

<details>
<summary>구현 세부 사항과 실험의 한계</summary>

- 05번에는 여러 버전의 보상 함수가 있습니다. 위 표는 마지막 두 학습 셀의 설정을 기준으로 정리했습니다. DAPO에서 착안해 전부 맞거나 전부 틀린 그룹을 거르는 함수도 작성했지만, 마지막 Round 2 루프는 전체 보상을 직접 사용합니다.
- Round 2에서는 KL 페널티 계수를 0.001로 설정했습니다. 참조 모델을 복제하는 코드가 있지만 실제 손실 함수의 KL 계산에는 균등 분포를 사용합니다.
- [08번 DPO 실험](notebooks/original_experiments/08_top5_training_and_title_recovery.ipynb)은 별도 경로입니다. 정답 계획·행동과 오답 계획·행동을 `chosen`과 `rejected`로 짝지어 선호 학습을 시도했습니다.
- 라운드별 성능 향상이나 예측 방식의 우열을 판단할 공통 검증 결과는 남아 있지 않습니다. 아래의 Recall@5 78.38%는 별도로 구현한 평균 퍼셉트론의 후보 검색 결과입니다.

</details>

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
