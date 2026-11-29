# 리뷰로 상품 검색하기

같은 상품의 리뷰 5개를 받아, 상품 5만 개의 카탈로그에서 해당 상품일 가능성이 높은 상품 ID 10개를 찾는다. 평가 지표는 Recall@10이다.

**최고 점수: Kaggle public Recall@10 0.82959** (`outputs_v9/학번_final.csv`)

## 결과

| 버전 | 주요 내용 | holdout R@10 | Kaggle public R@10 |
|---|---|---|---|
| v0 (`0659c19`) | e5-small-v2 파인튜닝, BM25 기본값, 배치 8, RRF | – | 0.62 |
| v1 (`kaggle-0.6645` 브랜치) | contriever-msmarco, BM25 튜닝, 배치 64, train 전체 재학습, RRF | 0.6245 | 0.6645 |
| v2 (`kaggle-0.7109` 브랜치) | 모델이 뽑은 hard negative로 2라운드 학습, tune에서 찾은 가중치로 점수 결합, 카테고리 채널 | 0.661 | 0.71094 |
| v3 (`kaggle-0.7207` 브랜치) | cross-encoder(MiniLM)로 상위 50개 재정렬 | 0.6705 | 0.72071 |
| v3b | MiniLM 재정렬 학습 설정 조정 | 0.679 | 0.72696 |
| v4 (`kaggle-0.7374` 브랜치) | 재정렬 모델을 ELECTRA-base cross-encoder로 교체 (쿼리당 상품 16개) | 0.696 | 0.73743 |
| v5 (`kaggle-0.7380` 브랜치) | 3라운드 시도(탈락), train 리뷰 채널(가중치 0.05), 재정렬기를 train 전체로 재학습 | 0.696 (검증 가능한 부분) | 약 0.7380 |
| v6 (`kaggle-0.7990` 브랜치) | 리뷰 메타데이터(판매 시기·도움돼요 수 등), 최종 단계 채널별 가중치 | 0.7235 (+ train 상품 매칭은 대리 검증) | 0.79897 |
| v7 (`kaggle-0.8276` 브랜치) | 학습형 최종 단계(gradient boosting), 두 번째 판매 시기 추정 | J 0.7249 (v6 방식 0.6973) | 0.82757 |
| v8 | 대리 쿼리 전부를 학습 예시로, 매칭 항목 세분화, 쿼리 정보, 후보 확대 | (검증 지름길로 부풀려짐) | 0.82566 |
| **v9 (`kaggle-0.8296` 브랜치, `main`)** | **v8에서 리뷰 개수에 따라 달라지는 쿼리 정보 제거 + "정답 모름" 대리 쿼리 추가** | **처음 보는 상품 0.741** | **0.82959** |

방식별 Recall@10 (holdout 2,000개, 학습·선택에 쓰지 않은 상품):

| 방식 | BM25 | 문자 TF-IDF | 사전학습 | 파인튜닝 | 카테고리 | RRF | 가중합 |
|---|---|---|---|---|---|---|---|
| v1 | 0.475 | 0.341 | 0.411 | 0.578 | – | **0.6245** | – |
| v2 | 0.4745 | 0.341 | 0.412 | 0.633 | 0.063 | 0.615 | **0.661** |

v3 재정렬 (holdout): 가중합 0.661 → **재정렬 결합 0.6705** (+0.95%p). Kaggle public도 0.71094 → 0.72071 (+0.98%p)로 같은 폭이 올랐다.

v3b → v4: 재정렬 모델을 MiniLM-L6(2,200만 파라미터)에서 ELECTRA-base(1억 1천만 파라미터)로 바꿨다. bi-encoder와 후보는 v2 그대로이고, holdout은 0.679 → 0.696 (+1.7%p), Kaggle public은 0.72696 → 0.73743 (+1.05%p)이다. holdout 0.696은 v5 실행에서 같은 모델·같은 후보로 다시 잰 값이다. 재정렬기 단독은 tune 0.6765로 bi-encoder 결합(0.674)과 비슷하고, 둘을 섞으면(λ=0.75) 0.713이 된다. tune 기준 1 epoch에서 가장 높았고 더 학습해도 오르지 않았다.

- 2라운드 학습: 파인튜닝 단독 0.578 → 0.633 (+5.5%p). tune 기준 epoch 0(시작 모델) 0.595 → epoch 1 0.633 → epoch 2 0.6385.
- 점수 결합: 같은 v2 모델에서 RRF 0.615 → 가중합 0.661 (+4.6%p). 찾은 가중치는 파인튜닝 3.0, BM25 0.25, 카테고리 0.25, 문자 0.1, 사전학습 0.1이다.
- 재정렬: cross-encoder 단독은 tune 0.6375로 파인튜닝 bi-encoder 단독(0.6375)과 비슷하지만, 둘을 섞으면(λ=1.0) tune 0.674 → 0.695가 된다. 두 모델이 서로 다른 실수를 해서 보완된다. epoch 1 → 2에서 loss(1.64 → 1.40)와 tune 점수(0.690 → 0.695)가 계속 올라, 학습을 더 하면 오를 여지가 있다.
- holdout 2,000개의 표준오차는 약 ±1%p다.

### 오류 분석 (v2 가중합, holdout)

| 정답 순위 | 1 | 2~5 | 6~10 | 11~30 | 31~50 | 51~100 | 100 밖 | 후보 밖 |
|---|---|---|---|---|---|---|---|---|
| 비율 | 34.4% | 22.1% | 9.7% | 15.4% | 6.7% | 5.1% | 6.8% | 3.3% |

- 정답이 상위 50개에 있는 비율은 88.2%로, R@10(66.1%)보다 22%p 높다. 후보를 못 찾는 것보다 순위를 잘못 매기는 경우가 더 많아서, v3에서 재정렬을 추가했다.
- 틀린 쿼리의 72%는 정답과 **같은 세부 카테고리**의 상품을 1위로 골랐다(대분류 기준 96.5%). 비슷한 상품끼리 헷갈리는 오류가 대부분이다.
- 리뷰가 가장 짧은 25% 쿼리는 R@10 0.606으로, 나머지(0.66~0.70)보다 낮다.
- 틀린 쿼리에서 1위로 고른 상품의 49.7%가 학습에 쓴 상품이다(카탈로그 비율은 32%). 학습한 상품 쪽으로 치우치는 경향이 있다.
- `--diagnose`로 다시 만들 수 있다(`diagnostics.json`, `case_study.txt`).

### 평가 원칙

Kaggle public 리더보드는 test의 약 50%로 계산되고, 최종 순위는 나머지 50%로 정해진다. 리더보드 점수를 보고 설정을 고르면 public 50%에 과적합될 수 있다. 그래서 다음 원칙을 따른다.

- epoch, 결합 방식, 가중치는 모두 **tune 구간**에서 고른다.
- 성능은 **holdout 구간**으로 판단한다.
- 리더보드는 holdout에서 고른 결과가 test에서도 같은 방향인지 확인하는 데만 쓴다. v0 → v1 → v2 → v3 → v3b → v4 동안 holdout과 리더보드는 같은 방향으로 움직였다.

## 최고 점수 재현

데이터 파일(`catalog.json`, `train_gold.json`, `test_queries.json`)을 `data/`에 넣고 실행한다.

```bash
pip install -r requirements.txt
bash run_all.sh 학번
```

- 1단계(L4 GPU 기준 약 3시간): BM25 hard negative로 파인튜닝한다. 결과로 `outputs_e5/finetuned_model`(fit 구간만 학습)과 `outputs_e5/full_model`(train 전체 학습)이 생긴다.
- 2단계(약 1~3시간): 두 모델에서 시작해 2라운드 학습을 하고 점수를 결합한다. 결과로 `outputs_v2/finetuned_model`, `outputs_v2/full_model`이 생긴다.
- 3단계(약 3~4시간): 2단계 모델의 결합 결과 상위 50개를 ELECTRA cross-encoder로 재정렬한다. 결과로 `outputs_v4/학번_final.csv`(제출 파일)가 생긴다.
- v5: 이어서 `bash run_v5.sh 학번`(약 6시간)을 실행하면 `outputs_v5/학번_final.csv`가 생긴다.
- 이전 단계 모델이 이미 있으면 그 단계는 건너뛴다. GPU 연산의 비결정성 때문에 점수가 조금 다를 수 있다.

## 방법

```
리뷰 5개 ─┬─ BM25 (제목×3, 판매처×2, 특징, 설명 / k1=8, b=1.0)
          ├─ 문자 3~5-gram TF-IDF (제목, 판매처)
          ├─ 사전학습 Contriever
          ├─ 파인튜닝 Contriever (2라운드)
          └─ 카테고리 일치도 log(P(카테고리|리뷰) · P(카테고리|상품))
                    ↓ 채널별 상위 100개를 합친 후보 풀, 쿼리별 z-score
             가중합 (가중치는 tune 구간에서 Recall@10 기준 탐색)
                    ↓ 상위 50개
             ELECTRA cross-encoder 재정렬: z(재정렬) + λ·z(가중합)  →  상위 10개
```

1. **데이터 분할**: train을 상품 ID 기준으로 fit 80%, tune 10%, holdout 10%로 나눈다. tune은 epoch와 결합 가중치를 고르는 데 쓰고, holdout은 성능 확인에만 쓴다.
2. **1라운드 학습**: 리뷰(최대 320토큰, 리뷰별로 토큰 예산을 나눔)와 정답 상품(최대 192토큰)을 양성 쌍으로 쓴다. 배치 내 다른 상품과 BM25 상위 오답을 음성으로 둔 contrastive loss(온도 0.02)로 인코더 전체를 학습한다. 배치는 64다.
3. **2라운드 학습**: 1라운드 모델이 직접 매긴 순위에서 3~30위 오답을 BM25 오답과 합쳐 쿼리당 2개씩 사용한다. 1~2위는 색상·크기만 다른 같은 상품일 수 있어 뺀다. 학습률은 1e-5다. tune 점수가 시작 모델(epoch 0)보다 오를 때만 채택한다.
4. **train 전체 재학습**: 고른 epoch 수만큼 train 20,000개 전체로 다시 학습해 test 예측에 쓴다. test 정답의 상당수(추정 약 46%)가 train 상품이라서, 학습에서 빠지는 상품이 없게 하려는 것이다.
5. **점수 결합**: 채널 점수를 쿼리마다 카탈로그 전체 기준 z-score로 바꾼다. tune 구간에서 좌표 상승법으로 가중치를 찾고, 같은 실행 안에서 v1 방식(RRF)과 비교해 tune 점수가 더 높은 방식을 최종으로 고른다.
6. **카테고리 채널**: 리뷰 → 카테고리, 상품 메타데이터 → 카테고리 분류기(TF-IDF + 로지스틱 회귀, 500개 클래스)를 학습한다. 라벨이 있는 상품은 out-of-fold 예측을 쓴다. 실제 라벨을 그대로 쓰면 그 상품들만 확신도가 높아져 모든 쿼리에서 순위가 올라가기 때문이다.
7. **cross-encoder 재정렬**: bi-encoder는 리뷰와 상품을 따로 인코딩해서, 같은 카테고리의 비슷한 상품을 구분하기 어렵다. cross-encoder는 `[CLS] 리뷰(256토큰) [SEP] 제목 | 판매처 | 특징 | 설명(224토큰) [SEP]`을 한 번에 읽고 점수 하나를 낸다. fit 쿼리마다 정답 1개와 비슷한 오답 15개(2단계 모델의 상위 30위 + BM25 상위 8개에서 추출)를 묶어, 정답을 고르는 softmax loss로 학습한다(ELECTRA-base, 배치 4쿼리, 학습률 2e-5, 최대 3 epoch 중 tune에서 고른 1 epoch, gradient checkpointing). v3의 MiniLM은 오답 7개, 배치 8, 학습률 3e-5, 2 epoch였다. 결합 결과 상위 50개에 대해 z(재정렬) + λ·z(가중합)으로 다시 정렬한다. epoch와 λ는 tune에서 고르며(λ=1.0), tune에서 가중합을 이기지 못하면 쓰지 않는다.

### 참고용 변형 (채점·선택에 쓰지 않음)

채점에는 `학번_final.csv`만 쓴다. 아래 파일은 로컬에서 검증할 수 없어(tune과 holdout의 정답은 학습에 없던 상품) 분석용으로만 생성한다. 리더보드로 고르면 public 50%에 과적합되므로 최종 결과에는 쓰지 않는다.

- `variant_neighbor_w*.csv`: test 리뷰와 각 train 상품의 리뷰 묶음 사이 유사도를 채널로 추가한다.
- `variant_dualsoftmax.csv`: P(상품|쿼리)와 P(쿼리|상품)을 결합한다. "test 정답 상품이 서로 겹치지 않는다"는 데이터 구조를 이용하는 방식이라, 모델 성능 개선으로 보지 않는다.

### v5: 남은 개선 4가지를 한 번에, 단계별로 검증

`bash run_v5.sh 학번`으로 실행한다(`outputs_v2/`, `outputs_v4/reranker` 필요). 한 번에 돌리지만 각 단계는 tune에서 이겨야만 쓰고, holdout 점수를 단계마다 `run_v5.log`에 남긴다.

| 단계 | 내용 | 채택 조건 / 확인 방법 |
|---|---|---|
| C | bi-encoder 3라운드: v2 모델에서 시작해, v2 모델이 직접 뽑은 오답으로 2 epoch 더 학습 | tune에서 epoch 0(v2 모델)보다 높을 때만. 아니면 v2 모델 재사용 |
| B | train 리뷰 채널(`--neighbor`): test 리뷰와 각 train 상품의 학습 리뷰 사이 유사도 | 대리 검증(아래)에서 tune +0.5%p 이상일 때만. holdout 대리 점수를 정답이 학습 상품인 경우/아닌 경우로 나눠 기록 |
| A | v4 ELECTRA 재정렬기를 새 후보에 적용(λ는 tune에서 다시 탐색) | tune에서 가중합보다 높을 때만 |
| D | 같은 방식으로 ELECTRA를 train 20,000개 전체로 새로 학습(`--rerank-full`) | holdout도 학습에 들어가 검증 불가. bi-encoder의 train 전체 재학습과 같은 원리. 학습이 잘못되면(학습한 holdout에서 A의 holdout 점수보다 낮으면) A의 재정렬기로 되돌림 |

결과 (`run_v5.log`, L4 기준 약 6시간 20분):

| 단계 | 결과 | 채택 |
|---|---|---|
| C | tune: epoch 0(v2) 0.6385 → epoch 1 0.633 → epoch 2 0.632 | 탈락, v2 모델 유지. 같은 방식의 학습은 v2에서 포화 |
| B | 대리 tune: 가중치 0 0.5715 → 0.05 0.577 (+0.55%p), 0.1 이상부터 하락(1.5에서 0.431). 대리 holdout 0.585 → 0.588: 정답이 학습 상품이면 0.571 → 0.587 (+1.6%p), 아니면 0.597 → 0.589 (−0.8%p) | 가중치 0.05로 채택했지만 효과는 노이즈 수준. 학습 리뷰가 있는 오답 상품도 같이 올라가서 가중치를 키우면 손해 |
| A | 재정렬: tune 0.674 → 0.713, holdout 0.661 → 0.696 | 채택 |
| D | 학습한 holdout에서 0.7145 (A는 학습 안 한 holdout 0.696), 정상 학습 확인 | 채택. Kaggle 기준 v4 대비 +0.06%p로 효과 거의 없음 |

**B의 대리 검증**: tune/holdout 정답은 fit에 없는 상품이라 train 리뷰 채널을 그대로는 검증할 수 없다. 그래서 tune 쿼리마다 리뷰 3개만 쿼리로 쓰고, 46%(test 정답 중 train 상품 비율 추정치)의 쿼리는 나머지 리뷰 2개를 정답 상품의 "알려진 학습 리뷰"로 둔다. fit 상품은 원래 학습 리뷰를 그대로 쓴다. 이렇게 하면 test와 같이 "일부 정답만 학습 리뷰가 있고, 학습 리뷰가 있는 오답도 많은" 상황에서 가중치를 고를 수 있다. 한계: 대리 쿼리는 리뷰 3개(test는 5개), 알려진 리뷰는 2개(test는 5개)라 실제 효과와 크기가 다를 수 있다.

### v6: 리뷰 메타데이터와 최종 단계 확장 (Kaggle 0.7380 → 0.79897)

`bash run_v6.sh 학번`으로 실행한다(`outputs_v2/`, `outputs_v4/reranker`, `outputs_v5/reranker_full` 필요, 학습 없음). 재정렬 점수는 `outputs_v6/ce/`에 저장되어, 중단 후 다시 실행하면 이어서 계산한다.

리뷰에는 본문 외에 작성 시각, 평점, 도움돼요 수, 구매 인증 여부가 있다. 카탈로그에는 날짜가 없다. train 20,000개로 분석한 결과:

| 신호 | 결과 | 사용 |
|---|---|---|
| 계절(리뷰 달) | 달로 대분류를 거의 못 맞힘: 상호정보량이 대분류 불확실성의 0.4% (섞은 경우 0.2%) | 안 씀 |
| 상품의 판매 시기 (train 상품) | 한 상품의 리뷰끼리 시기 차이 중앙값 168일, 같은 세부 카테고리 다른 상품과는 892일. 리뷰 3개 vs 2개로 같은 상품을 고르는 정확도(AUC) 0.83 | `meta_seen` |
| + 도움돼요 수, 평점, 구매 인증 | 도움돼요 수 단독 AUC 0.744(인기 상품일수록 많음). 합치면 0.83 → 0.877 | `meta_seen` |
| 판매 시기 (처음 보는 상품) | 상품 설명 → 리뷰 연도 예측(TF-IDF 릿지): 오차 1.8년(평균으로 찍으면 2.4년), 상관 0.69. 같은 카테고리 상품 구분 AUC 0.62~0.66 | `era` |
| 상품 설명에 적힌 연도 | 연도가 적힌 상품 1.4%뿐 | 안 씀 |
| 누수 여부 | test 리뷰 중 train 리뷰와 같은 것 0개 | – |

BM25 + 문자 + 카테고리만 쓴 CPU 실험: `era` 추가로 holdout 0.505 → 0.542. 판매 시기(`meta_seen`의 시간 부분)는 대리 holdout에서 정답이 train 상품이면 +14.7%p, 아니면 −7.9%p(시기가 비슷한 다른 train 상품도 올라감) → test 정답의 35% 이상이 train 상품이면 이득(추정 46%).

v6의 구성:

1. `era` 채널: 모든 상품. 가중치는 tune에서 다른 채널과 함께 찾는다(`--meta`).
2. `meta_seen` 채널: train 상품만. 대리 검증으로 가중치를 고르고, 재정렬 후 최종 단계에서도 대리 검증으로 다시 고른다. 후보 50개는 tune·test와 같게 이 채널 없이 뽑는다.
3. 최종 단계 확장(`--rerank-weights`): z(재정렬) + λ·z(가중합) 대신 채널·재정렬기마다 가중치를 tune에서 찾는다. λ 조합에서 출발하므로 tune에서 0.5%p 이상 오를 때만 쓴다.
4. 재정렬기 앙상블(`--rerank-extra`): v3b(또는 v3) MiniLM 재정렬기를 두 번째 점수로 추가. 구조가 다른 모델은 틀리는 곳이 달라 보완될 수 있다.
5. 속도: 재정렬 쌍을 길이순으로 묶어 padding을 줄이고, 학습 없는 실행은 bfloat16 가중치로 채점(`--rerank-bf16`).

결과 (`run_v6.log`, 학습 없이 약 3시간 10분, 대부분 test 재정렬 채점):

| 단계 | tune | holdout | 비고 |
|---|---|---|---|
| v5 가중합 → `era` 추가 | 0.673 → 0.6885 | 0.663 → 0.6745 | 판매 시기 예측 오차 1.74년(평균으로 찍으면 2.47년), 가중치 0.5 |
| 재정렬 (λ 조합) | 0.7205 | 0.709 | v5 0.696보다 +1.3%p: `era`가 후보와 결합 점수를 개선 |
| 최종 단계 채널별 가중치 | 0.7265 | **0.7235** | 재정렬 1, 가중합 0.75, BM25 0.1, 카테고리 0.25, `era` 0.5. MiniLM은 가중치 0(앙상블 효과 없음) |
| `meta_seen` (대리 검증, 최종 단계 가중치 0.75) | 0.6305 → 0.6705 | 0.629 → 0.6615 | 정답이 train 상품이면 0.602 → 0.712 (+11.0%p), 아니면 0.652 → 0.618 (−3.4%p) |

Kaggle 상승 분해: 모든 상품에 해당하는 부분(holdout) 0.696 → 0.7235 = +2.75%p, `meta_seen`의 대리 검증 기대치 0.46 × 11.0 − 0.54 × 3.4 ≈ +3.2%p, 합계 약 +6.0%p. 실제 Kaggle 상승 +6.1%p(0.7380 → 0.79897)와 거의 같아, 대리 검증과 "test 정답의 약 46%가 train 상품"이라는 추정이 맞았다고 볼 수 있다. test 최종 top-1의 66%가 train 상품으로, 정답 비율(약 46%)보다 많다 → 정답이 train 상품이 아닌 쿼리에서 잘못 올라오는 경우가 남아 있다.

검토했지만 넣지 않은 것: test 정답끼리 겹치지 않는다는 구조를 이용하는 배정(dual-softmax; 모델 성능이 아닌 데이터 구조 이용), 리뷰 날짜를 재정렬기 입력에 넣는 방식(재학습에 GPU 3시간 이상 → 다음 후보), 재정렬 깊이 100(test 채점 시간 2배).

### v7: 학습형 최종 단계 (Kaggle 0.79897 → 0.82757)

`bash run_v7.sh 학번`으로 실행한다(v6 결과 필요). v6가 저장한 재정렬 점수(`outputs_v6/ce/`)를 (쿼리, 상품) 쌍 단위로 재사용해 약 40분이면 끝난다.

v6의 남은 약점: test 최종 top-1의 66%가 train 상품인데 정답 중 train 상품은 약 46%. 정답이 처음 보는 상품인 쿼리에서 시기가 비슷한 train 상품이 1위로 올라오는 경우(대리 검증 −3.4%p)를 줄이는 것이 목표다.

1. 학습형 최종 단계(`--stage-model gbdt`): "가중치 × 점수의 합" 대신 gradient boosting 트리. 입력은 최종 단계 점수들에 더해, 후보가 train 상품인지, 재정렬 순위, 쿼리 안에서 가장 잘 맞는 train 상품의 매칭 점수와 그 차이, 재정렬 1·2위 차이. "매칭이 확실하고 재정렬 점수도 높을 때만 올린다" 같은 조건을 배울 수 있다.
2. 평가 기준 J = 0.54 × R@10(진짜 tune/holdout 쿼리: 리뷰 5개, 정답은 train 상품이 아님) + 0.46 × R@10(정답의 리뷰가 알려진 대리 쿼리). test의 두 경우를 비율대로 섞은 것이다. tune 5겹 교차검증 J가 v6 선형 최종 단계보다 0.5%p 이상 높을 때만 쓰고, holdout J를 함께 기록한다. 쓰기로 하면 tune + holdout 전체로 다시 학습해 test에 적용한다.
3. 두 번째 판매 시기 추정(`--era-knn`): bi-encoder 상품 임베딩에서 가장 비슷한 labelled 상품 20개의 리뷰 연도 평균. 최종 단계에만 넣어 후보는 바뀌지 않는다.

결과 (`run_v7.log`, 저장된 재정렬 점수 재사용으로 12분):

| | J (test 비율로 섞은 점수) | 진짜 쿼리 (정답이 처음 보는 상품) | 대리 쿼리 (정답의 리뷰를 앎) |
|---|---|---|---|
| v6 선형 최종 단계, tune | 0.7121 | 0.6885 | 0.7398 |
| 학습형, tune (5겹 교차검증) | 0.7294 | 0.7345 | 0.7234 |
| v6 선형 최종 단계, holdout | 0.6973 | 0.6845 | 0.7124 |
| **학습형, holdout** | **0.7249** | **0.7465** | 0.6995 |

holdout J +2.76%p, Kaggle +2.86%p로 다시 일치했다. 처음 보는 상품 쿼리가 +6.2%p로 크게 좋아졌다(train 상품 매칭이 없을 때의 0.7235보다도 높음). 정답의 리뷰를 아는 쿼리는 −1.3%p. test top-1 중 train 상품 비율 66% → 56%. 두 번째 판매 시기 추정(비슷한 상품의 리뷰 연도)은 오차 1.83년(릿지 1.74년).

### v8 (실험 중, `improve-v2` 브랜치): 정답이 train 상품인 쿼리 보강

`bash run_v8.sh 학번`으로 실행한다(v7 결과 필요, 약 50분). v7에서 정답이 train 상품인 대리 쿼리가 −1.3%p 내려간 부분을 노린다.

1. 학습 예시 확대: 대리 쿼리 2,000개 전부를 "정답의 리뷰를 아는" 예시로 쓴다(v7은 46%인 약 920개). 후보와 재정렬 점수는 어느 정답을 "아는지"와 무관하므로 추가 비용이 없다. 평가도 대리 holdout 2,000개 전부로 한다.
2. 매칭 정보 세분화: 합친 `meta_seen` 점수 외에 시기·도움돼요 수·평점·구매 인증의 차이를 따로, 그리고 쿼리 리뷰 시기의 퍼짐(표준편차, 범위) 등 쿼리 자체의 정보를 함께 넣는다.
3. 후보 확대(`--seen-candidates 10`): 기본 후보 50개 + train 상품 매칭을 넣은 결합 순위의 상위 10개. 정답이 train 상품인데 기본 후보 밖에 있던 경우를 찾을 수 있다. 새로 생긴 쌍만 재정렬 채점한다.

결과: Kaggle 0.82757 → 0.82566 (−0.19%p). 검증은 holdout J가 선형 대비 +4.8%p(v7은 +2.8%p), 대리 쿼리(정답의 리뷰를 앎) +2.9%p였는데 Kaggle에서 나오지 않았다. Kaggle 점수에서 처음 보는 상품 쿼리 몫(0.54 × holdout)을 빼고 역산한 test의 train 상품 쿼리 성능은 v6 0.933 → v7 0.923(대리 검증 −1.3%p와 일치) → v8 0.916(대리 검증 +2.9%p와 불일치). 추정 원인: 진짜 쿼리는 모두 리뷰 5개·정답 미지, 대리 쿼리는 모두 리뷰 3개·정답 앎인데, v8에 넣은 쿼리 리뷰 시기의 퍼짐이 리뷰 개수에 따라 달라 모델이 근거 대신 길이로 경우를 구분할 수 있었다(holdout도 같은 구조라 검증에 안 잡힘). top-1 중 train 상품 비율 56% → 47%. 확장 후보에 들어온 정답 비율은 대리 쿼리 tune 0.824, holdout 0.839.

### v9: v8의 지름길 제거 (Kaggle 0.82959)

`bash run_v9.sh 학번`(v8 결과 필요, 약 20분). 쿼리 리뷰 시기의 퍼짐 같은 쿼리 정보를 빼고(`--stage-query-context`로만 켬), 같은 대리 쿼리를 "정답을 모르는" 버전으로도 학습에 넣는다(`--proxy-unseen-share 0.5`: 처음 보는 상품 몫 54% 중 절반). 리뷰 3개짜리 쿼리가 두 경우 모두에 나오므로 리뷰 개수로는 경우를 구분할 수 없다.

결과 (`run_v9.log`): holdout 처음 보는 상품 0.741, 대리 쿼리(정답의 리뷰를 앎) 0.744(선형 0.736), 대리 쿼리(정답 모름) 0.6525(v6 방식은 매칭 때문에 0.652 → 0.618로 떨어졌던 경우). 정답의 리뷰를 아는 대리 쿼리에서 선형 대비 상승이 v8 +2.9%p → v9 +0.8%p로 줄어, v8의 상승 대부분이 리뷰 개수라는 지름길이었음이 확인됐다.

Kaggle 점수에서 역산한 test의 두 경우 (Kaggle ≈ 0.54 × 처음 보는 상품 + 0.46 × train 상품):

| | 처음 보는 상품 (holdout) | train 상품 (Kaggle에서 역산) | Kaggle |
|---|---|---|---|
| v6 | 0.6845 | 0.933 | 0.79897 |
| v7 | 0.7465 | 0.923 | 0.82757 |
| v8 | 0.749 | 0.916 | 0.82566 |
| v9 | 0.741 | **0.934** | **0.82959** |

v9는 train 상품 쿼리 성능을 v6 수준으로 되돌리면서 처음 보는 상품 쿼리의 상승 대부분을 유지했다. 남은 오류는 대부분 처음 보는 상품 쿼리 쪽이다(Kaggle 기준 약 14%p 대 3%p).

### v10 (실행 전): 재정렬 깊이 100 + 최종 단계 비교

`bash run_v10.sh 학번`으로 실행한다(v9 결과 필요). 신경망 학습은 없다. v9의 재정렬 점수(`outputs_v9/ce`)를 재사용하므로 새로 생기는 51~100위 쌍만 채점한다. 처음 보는 상품 쿼리(남은 오류 약 14%p)를 노린다.

1. **재정렬 깊이 50 → 100** (`--rerank-depth 100`): 결합 순위 51~100위에 정답이 있는 쿼리(v2 분석 기준 약 5%)는 깊이 50에서는 절대 맞힐 수 없다. 재정렬기와 학습형 최종 단계가 상위 100개를 보게 한다.
2. **최종 단계 비교** (`--stage-depths 50,100 --stage-variants ...`): 깊이 × 모델 조합을 tune 5겹 교차검증 J로 비교한다.
   - `gbdt`: v7~v9의 모델
   - `gbdt_bag`: 쿼리 80%, 특징 80%로 학습한 모델 5개의 평균. 분산이 줄어 private에서 더 안정적이다
   - `lgb_rank`: LightGBM LambdaMART. 후보마다 정답 확률을 맞히는 대신 쿼리 안의 순서를 직접 학습한다(`pip install lightgbm` 필요, 없으면 건너뜀)
   - `+x`: 쿼리 안 후보 기준의 특징을 추가한다. 주요 점수별 1위 후보와의 차이, 순위, 상위 10개 일치 수다. 모델 점수의 크기 자체는 쓰지 않는다(tune/holdout과 test의 재정렬기가 달라 점수 크기가 다를 수 있음). 상품 길이 같은 상품 자체의 특징은 넣지 않았다. train 상품과 나머지 카탈로그 상품의 차이를 배워 버릴 수 있기 때문이다.
3. **선택 규칙**: 첫 조합(깊이 50 + `gbdt`)이 기준이고 v9를 그대로 재현한다(합성 데이터에서 v9 출력과 바이트 단위로 같음을 확인). 다른 조합은 tune(CV) J가 기준보다 0.3%p 이상 높을 때만 고른다. holdout J와 기준 대비 맞힌/틀린 쿼리 수(부호 검정)는 모든 조합에 대해 기록하지만 선택에는 쓰지 않는다. 쿼리별 결과는 `outputs_v10/stage_hits.npz`에 저장한다.
4. **최종 제출 판단**: 고른 조합의 holdout이 기준 대비 처음 보는 상품(`real`)에서 이긴 쿼리가 진 쿼리보다 많을 때만 `학번_final.csv`를 쓴다. 아니면 `ablation_stage_baseline.csv`(v9와 같은 설정)를 제출한다. 조합 12개 중 최댓값을 고르면 tune 점수가 낙관적으로 나오므로, holdout에서 방향이 같은지 한 번 더 확인하는 것이다. 정답 리뷰를 아는 대리 쿼리(`seen`)만 오르고 `real`·`unseen`이 내려가면 v8과 같은 지름길을 의심한다.

소요 시간: 새 쌍 채점 시간은 새 쌍 수 ≈ 50 × (tune·holdout·대리 쿼리 약 8천 개 + test 쿼리 수)를 처리 속도로 나눈 값이다. 로그의 `Reranking ...: ... pairs/s, at most N min left`로 확인한다. 최종 단계 조합 12개는 CPU로 약 10~15분이다. 중간에 끊겨도 같은 명령으로 다시 실행하면 이어서 진행한다. 재정렬 점수 캐시는 이제 지금까지 채점한 쌍을 모두 보관하므로, 같은 출력 폴더로 다시 실행할 때(`SRC=outputs_v10 OUT=outputs_v10b VARIANTS=gbdt bash run_v10.sh 학번` 등)는 채점 없이 20~30분이다. 너무 느리면 `DEPTH=75`로 줄인다.

결과: (실행 후 기록)

## 사전학습 모델과 Honor Code

과제는 공개 사전학습 모델 사용을 허용하되 Amazon 상품 데이터로 파인튜닝된 모델은 제외한다. 그래서 학습 데이터가 가장 명확하게 공개된 모델을 기본값으로 쓴다.

| 모델 | 학습 데이터 | 근거 |
|---|---|---|
| **facebook/contriever-msmarco** (기본) | BERT-base → 영어 Wikipedia + CCNet 비지도 대조학습 → MS MARCO 파인튜닝 | [Contriever 논문](https://arxiv.org/abs/2112.09118), [GitHub](https://github.com/facebookresearch/contriever) |
| **cross-encoder/ms-marco-electra-base** (v4 재정렬) | ELECTRA-base(BERT와 같은 영어 Wikipedia + BooksCorpus로 사전학습) → MS MARCO Passage Ranking | [모델 카드](https://huggingface.co/cross-encoder/ms-marco-electra-base), [ELECTRA 논문](https://arxiv.org/abs/2003.10555) |
| cross-encoder/ms-marco-MiniLM-L6-v2 (v3 재정렬) | MiniLM(영어 Wikipedia, BookCorpus, OpenWebText2, CC-News, Stories로 학습한 모델을 증류) → MS MARCO Passage Ranking | [모델 카드](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2), [MiniLM 논문](https://arxiv.org/abs/2002.10957) |
| intfloat/e5-small-v2 (`--model`로 선택) | CCPairs(Reddit, StackExchange, Wikipedia, S2ORC, Common Crawl, 뉴스 등) → MS MARCO, NQ, NLI | [E5 논문](https://arxiv.org/abs/2212.03533) |

검토 후 제외한 모델: nomic-embed-text(사전학습 데이터에 Amazon Reviews 포함), sentence-transformers `multi-qa-*`(Amazon QA 포함).

Contriever의 main 브랜치에는 `pytorch_model.bin`만 있다. 그래서 Hugging Face 변환 봇이 같은 저장소에 올린 safetensors 버전(`refs/pr/2`, 가중치 동일)을 사용한다. 외부 LLM API는 사용하지 않았다.

## 변경 이력

| 버전 | 변경 | 근거 |
|---|---|---|
| v1 | BM25 `k1=1.2, b=0.75` → `k1=8.0, b=1.0` | 2,000개 검증 쿼리에서 BM25 단독 R@10 0.294 → 0.453, R@100 0.610 → 0.812 |
| v1 | 학습 배치 8 → 64, epoch 2 → 3, warmup + linear decay | 배치 내 오답 수 증가 |
| v1 | 최종 모델을 train 전체로 재학습 | 학습에서 빠지던 20% 상품도 임베딩 학습 |
| v1 | 기본 모델 e5-small-v2 → contriever-msmarco | 학습 데이터 출처가 가장 명확함 (Honor Code) |
| v1 | `top()` 메모리 누수 수정 | `argsort(...)[:k]`가 5만 개짜리 배열 전체를 붙잡아 test 예측에서 약 37GB 사용 → 30GB 인스턴스가 다운됨 |
| v1 | `--predict-from`, `--cache-dir`, 순위 계산 체크포인트 | 중단된 실행을 학습 없이 이어서 예측 |
| v2 | 모델이 뽑은 hard negative로 2라운드 학습, 쿼리당 오답 1 → 2개 | holdout 파인튜닝 단독 0.578 → 0.633 |
| v2 | 점수 가중합 결합 (tune에서 가중치 탐색) | holdout RRF 0.615 → 가중합 0.661 (같은 모델) |
| v2 | 카테고리 채널 | 단독 0.063, 결합 가중치 0.25 |
| v2 | CPU 순위 계산을 `ranking.py`로 분리 | torch 없이 실데이터로 테스트 가능 |
| v3 | 오류 분석(`--diagnose`) | 정답의 22%가 11~50위, 오류의 72%가 같은 세부 카테고리 → 재정렬로 결정 |
| v3 | cross-encoder 재정렬(`--rerank`) | holdout 0.661 → 0.6705, Kaggle 0.71094 → 0.72071 |
| v3b | MiniLM 재정렬 학습 설정 조정 | holdout 0.6705 → 0.679, Kaggle 0.72071 → 0.72696 |
| v4 | 재정렬 모델 MiniLM → ELECTRA-base, 쿼리당 상품 8 → 16개, 3 epoch | Kaggle 0.72696 → 0.73743. 큰 모델이 같은 카테고리의 비슷한 상품을 더 잘 구분 |
| v9 | 리뷰 개수에 따라 달라지는 쿼리 정보 제거, "정답 모름" 대리 쿼리 추가(`--proxy-unseen-share 0.5`) | Kaggle 0.82566 → 0.82959 (v7 0.82757) |
| v8 | 대리 쿼리 전부 학습, 매칭 항목 세분화, 쿼리 정보, 후보 확대(`--seen-candidates 10`) | Kaggle 0.82757 → 0.82566. 검증 +2%p는 리뷰 개수 지름길 |
| v7 | 학습형 최종 단계(`--stage-model gbdt`), 비슷한 상품으로 판매 시기 추정(`--era-knn`), 재정렬 점수 쌍 단위 재사용 | holdout J 0.6973 → 0.7249, Kaggle 0.79897 → 0.82757 |
| v6 | `era` 채널(상품 설명 → 판매 시기) | holdout 가중합 0.663 → 0.6745, 재정렬 0.696 → 0.709 |
| v6 | 최종 단계 채널별 가중치(`--rerank-weights`) | holdout 0.709 → 0.7235 |
| v6 | `meta_seen`(train 상품의 리뷰 시기·도움돼요 수·평점·구매 인증) | 대리 holdout 0.629 → 0.6615. Kaggle 0.7380 → 0.79897 (전체) |
| v6 | MiniLM 재정렬기 앙상블(`--rerank-extra`) | 가중치 0, 효과 없음 |
| v5 | bi-encoder 3라운드 | tune 0.6385 → 0.633으로 탈락 |
| v5 | train 리뷰 채널 + 대리 검증(`--neighbor`) | 대리 holdout +0.3%p (학습 상품 +1.6%p, 나머지 −0.8%p), 가중치 0.05 |
| v5 | 재정렬기를 train 전체로 재학습(`--rerank-full`) | Kaggle 0.73743 → 약 0.7380 (B 포함) |
| v4 | safetensors 변환 PR 자동 사용, `--rerank-grad-checkpointing` | ELECTRA 저장소에 `.bin`만 있어 최신 torch에서 로딩 실패, 상품 16개 × 480토큰 학습 시 메모리 부족 |

## AWS SageMaker에서 실행 (수업 환경: ml.g6.2xlarge, NVIDIA L4 24GB, RAM 30GB)

JupyterLab의 `conda_pytorch` 노트북에서 실행한다. torch는 커널에 설치된 것을 그대로 쓴다.

```python
%pip install -q transformers==4.51.3 threadpoolctl==3.6.0 scikit-learn lightgbm
import os
os.environ["HF_HOME"] = "/home/ec2-user/SageMaker/hf"   # 모델 캐시를 영구 디스크에 저장
%cd /home/ec2-user/SageMaker/<프로젝트 폴더>
```

```bash
# 동작 확인 (수 분)
!python retrieval.py --data data --quick --epochs 1 --output smoke
# 전체 재현 (1단계 + 2단계)
!bash run_all.sh 학번
# 2단계만 (1단계 모델이 있을 때)
!PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=4 nice -n 10 python retrieval.py \
    --data data --student-id 학번 \
    --init-model outputs_e5/finetuned_model --init-full-model outputs_e5/full_model \
    --negatives model --epochs 2 --learning-rate 1e-5 --grad-checkpointing \
    --cache-dir outputs_e5/cache --output outputs_v2 > run_v2.log 2>&1
# 3단계만 (2단계 모델이 있을 때): ELECTRA 재정렬. 2단계의 test 인코딩·후보 점수를 복사해 재사용하면 약 20분 절약
!mkdir -p outputs_v4 && cp -r outputs_v2/cache outputs_v2/pools_test_outputs_v2_full_model outputs_v4/
!PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=4 nice -n 10 python retrieval.py \
    --data data --student-id 학번 \
    --init-model outputs_v2/finetuned_model --epochs 0 --predict-from outputs_v2/full_model \
    --rerank --rerank-model cross-encoder/ms-marco-electra-base --rerank-epochs 3 --rerank-group 16 \
    --rerank-batch 4 --rerank-lr 2e-5 --rerank-grad-checkpointing \
    --cache-dir outputs_e5/cache --output outputs_v4 > run_v4.log 2>&1
```

진행 상황은 Terminal에서 `tail -f run_v4.log`로 본다. 출력을 파일로만 보내면 Jupyter 화면 부담이 적다.

### 출력 (`outputs_v4/`)

- `학번_final.csv`: tune 점수가 가장 높은 방식의 test 예측 (채점되는 유일한 제출 파일)
- `ablation_*.csv`: 채널별, RRF, 가중합 예측
- `variant_*.csv`: 참고용 변형 (채점·선택에 쓰지 않음)
- `metrics.json`: 방식별 tune/holdout Recall@10, 결합 가중치, 재정렬 epoch별 점수와 λ, 선택된 방식
- `reranker/`: tune에서 고른 cross-encoder

## 문제 해결

| 증상 | 원인과 해결 |
|---|---|
| `CUDA out of memory` (재정렬 학습 중) | ELECTRA-base에 상품 16개 × 480토큰이면 메모리가 큼 → `--rerank-grad-checkpointing`, `--rerank-batch 4` |
| `CUDA out of memory` (bi-encoder 학습 중) | 쿼리당 오답 2개면 한 step에 상품이 최대 192개 올라감 → `--grad-checkpointing`과 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` 사용. 그래도 부족하면 `--hard-negatives 1` |
| Jupyter가 응답하지 않음 (test 예측 중) | v1의 `top()` 메모리 누수로 RAM 30GB를 넘음 → 수정됨. 출력은 로그 파일로 보내고 `OMP_NUM_THREADS=4 nice -n 10`으로 CPU 여유를 남김 |
| 실행이 중간에 끊김 | `--cache-dir`과 `--predict-from`으로 다시 실행하면 저장된 인코딩과 순위 계산 결과(2,000개 단위)를 재사용 |

## 파일 구성

| 파일 | 내용 |
|---|---|
| `retrieval.py` | 데이터 분할, 토큰화, Contriever 학습(1·2라운드), cross-encoder 재정렬, 인코딩, 실행 흐름 |
| `ranking.py` | BM25·문자 TF-IDF, 카테고리 분류기, 후보 풀, 점수 결합, 가중치 탐색, 재정렬 점수 결합, 오류 분석, dual-softmax (torch 불필요) |
| `run_all.sh` | 최고 점수 재현 스크립트 |
| `run_v5.sh` | v5(C→B→A→D) 실행 스크립트, `run_all.sh` 다음에 실행 |
| `run_v6.sh` | v6(리뷰 메타데이터, 최종 단계 확장) 실행 스크립트, v5 다음에 실행 |
| `run_v7.sh` | v7(학습형 최종 단계) 실행 스크립트, v6 다음에 실행 |
| `run_v8.sh` | v8 실행 스크립트, v7 다음에 실행 |
| `run_v9.sh` | v9 실행 스크립트, v8 다음에 실행 |
| `run_v10.sh` | v10(재정렬 깊이 100, 최종 단계 깊이 × 모델 비교) 실행 스크립트, v9 다음에 실행 |
| `check_submission.py` | 제출 파일 형식 검사(행 수, query_id, 쿼리당 서로 다른 카탈로그 상품 10개)와 이전 제출과의 비교 |
| `requirements.txt` | 패키지 버전 |
