# 리뷰로 상품 검색하기

같은 상품의 리뷰 5개를 받아, 상품 5만 개의 카탈로그에서 해당 상품일 가능성이 높은 상품 ID 10개를 찾는다. 평가 지표는 Recall@10이다.

**최고 점수: Kaggle public Recall@10 0.71094** (`outputs_v2/학번_final.csv`)

## 결과

| 버전 | 주요 내용 | holdout R@10 | Kaggle public R@10 |
|---|---|---|---|
| v0 (`0659c19`) | e5-small-v2 파인튜닝, BM25 기본값, 배치 8, RRF | – | 0.62 |
| v1 (`kaggle-0.6645` 브랜치) | contriever-msmarco, BM25 튜닝, 배치 64, train 전체 재학습, RRF | 0.6245 | 0.6645 |
| **v2 (`kaggle-0.7109` 브랜치, `main`)** | **모델이 뽑은 hard negative로 2라운드 학습, tune에서 찾은 가중치로 점수 결합, 카테고리 채널** | **0.661** | **0.71094** |

방식별 Recall@10 (holdout 2,000개, 학습·선택에 쓰지 않은 상품):

| 방식 | BM25 | 문자 TF-IDF | 사전학습 | 파인튜닝 | 카테고리 | RRF | 가중합 |
|---|---|---|---|---|---|---|---|
| v1 | 0.475 | 0.341 | 0.411 | 0.578 | – | **0.6245** | – |
| v2 | 0.4745 | 0.341 | 0.412 | 0.633 | 0.063 | 0.615 | **0.661** |

- 2라운드 학습: 파인튜닝 단독 0.578 → 0.633 (+5.5%p). tune 기준 epoch 0(시작 모델) 0.595 → epoch 1 0.633 → epoch 2 0.6385.
- 점수 결합: 같은 v2 모델에서 RRF 0.615 → 가중합 0.661 (+4.6%p). 찾은 가중치는 파인튜닝 3.0, BM25 0.25, 카테고리 0.25, 문자 0.1, 사전학습 0.1이다.
- holdout 2,000개의 표준오차는 약 ±1%p다.

### 평가 원칙

Kaggle public 리더보드는 test의 약 50%로 계산되고, 최종 순위는 나머지 50%로 정해진다. 리더보드 점수를 보고 설정을 고르면 public 50%에 과적합될 수 있다. 그래서 다음 원칙을 따른다.

- epoch, 결합 방식, 가중치는 모두 **tune 구간**에서 고른다.
- 성능은 **holdout 구간**으로 판단한다.
- 리더보드는 holdout에서 고른 결과가 test에서도 같은 방향인지 확인하는 데만 쓴다. v0 → v1 → v2 동안 holdout과 리더보드는 같은 방향으로 움직였다.

## 최고 점수 재현

데이터 파일(`catalog.json`, `train_gold.json`, `test_queries.json`)을 `data/`에 넣고 실행한다.

```bash
pip install -r requirements.txt
bash run_all.sh 학번
```

- 1단계(L4 GPU 기준 약 3시간): BM25 hard negative로 파인튜닝한다. 결과로 `outputs_e5/finetuned_model`(fit 구간만 학습)과 `outputs_e5/full_model`(train 전체 학습)이 생긴다.
- 2단계(약 1~3시간): 두 모델에서 시작해 2라운드 학습을 하고 점수를 결합한다. 결과로 `outputs_v2/학번_final.csv`가 생긴다.
- 1단계 모델이 이미 있으면 1단계는 건너뛴다. GPU 연산의 비결정성 때문에 점수가 조금 다를 수 있다.

## 방법

```
리뷰 5개 ─┬─ BM25 (제목×3, 판매처×2, 특징, 설명 / k1=8, b=1.0)
          ├─ 문자 3~5-gram TF-IDF (제목, 판매처)
          ├─ 사전학습 Contriever
          ├─ 파인튜닝 Contriever (2라운드)
          └─ 카테고리 일치도 log(P(카테고리|리뷰) · P(카테고리|상품))
                    ↓ 채널별 상위 100개를 합친 후보 풀, 쿼리별 z-score
             가중합 (가중치는 tune 구간에서 Recall@10 기준 탐색)  →  상위 10개
```

1. **데이터 분할**: train을 상품 ID 기준으로 fit 80%, tune 10%, holdout 10%로 나눈다. tune은 epoch와 결합 가중치를 고르는 데 쓰고, holdout은 성능 확인에만 쓴다.
2. **1라운드 학습**: 리뷰(최대 320토큰, 리뷰별로 토큰 예산을 나눔)와 정답 상품(최대 192토큰)을 양성 쌍으로 쓴다. 배치 내 다른 상품과 BM25 상위 오답을 음성으로 둔 contrastive loss(온도 0.02)로 인코더 전체를 학습한다. 배치는 64다.
3. **2라운드 학습**: 1라운드 모델이 직접 매긴 순위에서 3~30위 오답을 BM25 오답과 합쳐 쿼리당 2개씩 사용한다. 1~2위는 색상·크기만 다른 같은 상품일 수 있어 뺀다. 학습률은 1e-5다. tune 점수가 시작 모델(epoch 0)보다 오를 때만 채택한다.
4. **train 전체 재학습**: 고른 epoch 수만큼 train 20,000개 전체로 다시 학습해 test 예측에 쓴다. test 정답의 상당수(추정 약 46%)가 train 상품이라서, 학습에서 빠지는 상품이 없게 하려는 것이다.
5. **점수 결합**: 채널 점수를 쿼리마다 카탈로그 전체 기준 z-score로 바꾼다. tune 구간에서 좌표 상승법으로 가중치를 찾고, 같은 실행 안에서 v1 방식(RRF)과 비교해 tune 점수가 더 높은 방식을 최종으로 고른다.
6. **카테고리 채널**: 리뷰 → 카테고리, 상품 메타데이터 → 카테고리 분류기(TF-IDF + 로지스틱 회귀, 500개 클래스)를 학습한다. 라벨이 있는 상품은 out-of-fold 예측을 쓴다. 실제 라벨을 그대로 쓰면 그 상품들만 확신도가 높아져 모든 쿼리에서 순위가 올라가기 때문이다.

### 참고용 변형 (채점·선택에 쓰지 않음)

채점에는 `학번_final.csv`만 쓴다. 아래 파일은 로컬에서 검증할 수 없어(tune과 holdout의 정답은 학습에 없던 상품) 분석용으로만 생성한다. 리더보드로 고르면 public 50%에 과적합되므로 최종 결과에는 쓰지 않는다.

- `variant_neighbor_w*.csv`: test 리뷰와 각 train 상품의 리뷰 묶음 사이 유사도를 채널로 추가한다.
- `variant_dualsoftmax.csv`: P(상품|쿼리)와 P(쿼리|상품)을 결합한다. "test 정답 상품이 서로 겹치지 않는다"는 데이터 구조를 이용하는 방식이라, 모델 성능 개선으로 보지 않는다.

## 사전학습 모델과 Honor Code

과제는 공개 사전학습 모델 사용을 허용하되 Amazon 상품 데이터로 파인튜닝된 모델은 제외한다. 그래서 학습 데이터가 가장 명확하게 공개된 모델을 기본값으로 쓴다.

| 모델 | 학습 데이터 | 근거 |
|---|---|---|
| **facebook/contriever-msmarco** (기본) | BERT-base → 영어 Wikipedia + CCNet 비지도 대조학습 → MS MARCO 파인튜닝 | [Contriever 논문](https://arxiv.org/abs/2112.09118), [GitHub](https://github.com/facebookresearch/contriever) |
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

## AWS SageMaker에서 실행 (수업 환경: ml.g6.2xlarge, NVIDIA L4 24GB, RAM 30GB)

JupyterLab의 `conda_pytorch` 노트북에서 실행한다. torch는 커널에 설치된 것을 그대로 쓴다.

```python
%pip install -q transformers==4.51.3 threadpoolctl==3.6.0 scikit-learn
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
# 중단됐을 때: 학습된 모델로 예측만 다시 (인코딩·순위 계산 결과 재사용)
!python retrieval.py --data data --student-id 학번 --init-model outputs_e5/finetuned_model \
    --predict-from outputs_v2/full_model --cache-dir outputs_e5/cache --output outputs_v2 > predict.log 2>&1
```

진행 상황은 Terminal에서 `tail -f run_v2.log`로 본다. 출력을 파일로만 보내면 Jupyter 화면 부담이 적다.

### 출력 (`outputs_v2/`)

- `학번_final.csv`: tune 점수가 가장 높은 방식의 test 예측 (채점되는 유일한 제출 파일)
- `ablation_*.csv`: 채널별, RRF 예측
- `variant_*.csv`: 참고용 변형 (채점·선택에 쓰지 않음)
- `metrics.json`: epoch별 tune 점수, 방식별 tune/holdout Recall@10, 결합 가중치, 선택된 방식
- `finetuned_model/`, `full_model/`: 2라운드 모델

## 문제 해결

| 증상 | 원인과 해결 |
|---|---|
| `CUDA out of memory` (학습 중) | 쿼리당 오답 2개면 한 step에 상품이 최대 192개 올라감 → `--grad-checkpointing`과 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` 사용. 그래도 부족하면 `--hard-negatives 1` |
| Jupyter가 응답하지 않음 (test 예측 중) | v1의 `top()` 메모리 누수로 RAM 30GB를 넘음 → 수정됨. 출력은 로그 파일로 보내고 `OMP_NUM_THREADS=4 nice -n 10`으로 CPU 여유를 남김 |
| 실행이 중간에 끊김 | `--cache-dir`과 `--predict-from`으로 다시 실행하면 저장된 인코딩과 순위 계산 결과(2,000개 단위)를 재사용 |

## 파일 구성

| 파일 | 내용 |
|---|---|
| `retrieval.py` | 데이터 분할, 토큰화, Contriever 학습(1·2라운드), 인코딩, 실행 흐름 |
| `ranking.py` | BM25·문자 TF-IDF, 카테고리 분류기, 후보 풀, 점수 결합, 가중치 탐색, dual-softmax (torch 불필요) |
| `run_all.sh` | 최고 점수 재현 스크립트 |
| `requirements.txt` | 패키지 버전 |
