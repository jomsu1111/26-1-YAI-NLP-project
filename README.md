# LLM 환각 탐지: 특징 추출 + XGBoost

XGBoost로 환각을 탐지하는 파이프라인입니다. HaluEval 30,000건에서 context와 response 사이의 일관성 특징(NLI, SBERT, NER Jaccard, ROUGE-L, GPT 사실성 점수)을 뽑아 분류기 입력으로 씁니다. YAI(연세대 인공지능 학회) 26-1 NLP 프로젝트팀에서 진행했습니다.

## 배경

LLM은 context에 없는 내용을 지어내기도 합니다. 이 프로젝트는 그런 환각을 LLM에게 직접 판정시키지 않고 해석 가능한 특징으로 잡을 수 있는지 확인합니다. 비교 기준으로 LLM-as-judge(gpt-5-mini)도 돌렸고 F1 0.7592가 나왔습니다 (`results/llm_judge_report.txt`).

이 저장소의 최종 모델은 GPT 사실성 점수까지 넣은 XGBoost v4입니다. 팀 발표의 최종 모델(TabPFN + 자체 NLI + span 특징)은 다른 버전이며 이 저장소에 들어 있지 않습니다.

## 팀과 역할

- YAI 26-1 NLP 프로젝트팀, 4명(2+2 서브팀)
- 담당: 특징 추출(NLI, SBERT, ROUGE-L, NER Jaccard). 발표에서는 Introduction, Features, Datasets 파트를 맡았습니다.

## 방법

- **데이터**: HaluEval QA·Summarization·Dialogue 각 10,000건, 환각 비율 50%. 층화 분할 train 70 / val 15 / test 15 (test 4,500건).
- **특징**

| 특징 | 방법 |
|---|---|
| `nli_score` | `cross-encoder/nli-deberta-v3-large`, context→response ENTAILMENT 확률 |
| `ner_jaccard` | spaCy `en_core_web_trf`, 두 텍스트 NER 집합의 Jaccard |
| `sbert_cosine` | `all-mpnet-base-v2` 임베딩 코사인 |
| `rouge_l` | ROUGE-L precision, response 단어가 context에 나오는 정도 |
| `gpt_factuality` | `gpt-4o-mini`가 매긴 사실성 점수 (0~1) |

- **분류기**: XGBoost + Optuna. 특징 조합 v1~v4를 비교합니다.

## 결과

특징 조합 비교 (val 기준, `results/feature_comparison.csv`)

| 버전 | 특징 | AUROC | F1 |
|---|---|---:|---:|
| v1 | NLI + NER + SBERT | 0.7218 | 0.6655 |
| v2 | NLI + ROUGE-L + SBERT | 0.8159 | 0.7442 |
| v3 | NLI + NER + SBERT + ROUGE-L | 0.8279 | 0.7529 |
| v4 | v3 + GPT 사실성 | 0.9119 | 0.8291 |

최종 v4, test 4,500건 (`results/evaluation_report.txt`): AUROC 0.9092, F1 0.8286, Precision 0.8180, Recall 0.8394. 분류 임계값은 val F1이 최대가 되는 0.46으로 잡았습니다.

도메인별 test AUROC와 오류율 (`scripts/step8_error_analysis.py` 출력 기준)

| 도메인 | AUROC | 오류율 | FP | FN |
|---|---:|---:|---:|---:|
| QA | 0.9960 | 6.6% | 4 (0.3%) | 94 (6.4%) |
| Dialogue | 0.8712 | 20.2% | 198 (13.2%) | 105 (7.0%) |
| Summarization | 0.8369 | 25.1% | 219 (14.4%) | 163 (10.7%) |

- 요약이 가장 어렵습니다. 대화는 정상 응답을 환각으로 판정하는 FP가 많습니다.
- v4에서 `gpt_factuality`의 importance는 0.7257로 가장 큽니다. 이 모델의 성능 상당 부분이 GPT가 준 점수에서 나옵니다. SHAP 기준으로도 `gpt_factuality`, `rouge_l`, `sbert_cosine` 순서입니다 (`figures/shap_bar.png`).
- GPT 없이 쓸 수 있는 특징만으로는 v3(val F1 0.7529)가 가장 좋습니다.

### LLM-as-judge 비교

`step9_llm_as_judge.py`는 전체 30,000건에서 도메인별 1,000건을 층화 추출해 gpt-5-mini에게 환각 여부를 이진 판정시킵니다. API 호출이 실패한 행을 빼면 2,998건이 남습니다. 이 표본에서 F1 0.7592, Accuracy 0.7258, Precision 0.6782, Recall 0.8623이 나왔습니다. 정상 응답을 환각으로 판정한 경우가 615건으로 많아서 Precision이 낮습니다. 결과 요약은 `results/llm_judge_summary.md`에 있습니다.

judge는 2,998건 표본이고 v4는 test 4,500건이라 평가 표본이 다릅니다. 두 수치를 같은 조건의 비교로 읽으면 안 됩니다.

## 실행 방법

스크립트가 상대경로(`../data` 등)를 쓰므로 `scripts/`에서 실행합니다.

```bash
pip install xgboost optuna shap scikit-learn sentence-transformers transformers \
            spacy rouge-score openai torch pandas numpy matplotlib datasets
python -m spacy download en_core_web_trf

cd scripts
python step1_load_and_inspect.py      # HaluEval 로드
python step2_format_unify.py          # 3개 도메인 통일 → unified_dataset.csv
python step3_feature_extraction.py    # NLI/NER/SBERT/ROUGE-L (약 6~7시간)
export OPENAI_API_KEY="..."
python step3_gpt_factuality.py        # GPT 사실성 (gpt-4o-mini, 약 $2.5)
python step4_split.py
python step5_train_xgboost.py         # Optuna 튜닝, v1~v4
python step6_evaluate.py
python step7_analysis.py              # SHAP, calibration, ROC
python step8_error_analysis.py        # FP/FN 분석
python step9_llm_as_judge.py          # 비교 기준: LLM-as-judge (gpt-5-mini)
python step10_llm_judge_analysis.py   # judge 결과 집계
```

미리 계산한 특징(`data/feature_matrix.csv`)과 분할(`splits/`)이 들어 있어 step5부터 바로 돌릴 수 있습니다.

## 구조

```
scripts/   step1~10 파이프라인, step3_add_rouge_l.py (기존 feature_matrix에 ROUGE-L 열만 추가),
           ragtruth_span_example.py (RAGTruth span 라벨 예시 출력, 파이프라인 밖)
data/      unified_dataset.csv, feature_matrix.csv, gpt_factuality_scores.csv, 예측 결과, LLM judge 결과
splits/    train/val/test
models/    xgb_model_v1~v4 (.pkl)
results/   평가 리포트, Optuna 결과, 오류 분석, LLM judge 리포트·요약
figures/   SHAP, calibration, 도메인별 ROC, 오류 분석 (v3는 figures/v3/)
```

`ragtruth_span_example.py`는 발표용 예시입니다. HuggingFace의 RAGTruth(`leobianco/ragtruth`)를 내려받아 환각 span이 response 어디에 있는지 보여 줍니다. 이 저장소의 모델 학습에는 쓰이지 않습니다.

데이터는 HaluEval(`pminervini/HaluEval`)을 가공한 것입니다. 원 데이터의 라이선스와 출처를 따릅니다.
