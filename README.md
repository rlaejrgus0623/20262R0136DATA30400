# 리뷰로 상품 검색하기

같은 상품의 리뷰 5개를 받아 카탈로그에서 상품 ID 10개를 검색한다. 코드는 `retrieval.py`(GPU: 학습·인코딩)와 `ranking.py`(CPU: BM25·카테고리·후보 풀·점수 결합)로 나뉜다. 기본 모델은 [facebook/contriever-msmarco](https://huggingface.co/facebook/contriever-msmarco)다.

## 사전학습 모델과 Honor Code

과제는 공개 사전학습 모델 사용을 허용하되 Amazon 상품 데이터로 파인튜닝된 모델은 제외한다. 학습 데이터가 가장 명확하게 공개된 모델을 기본값으로 쓴다.

| 모델 | 학습 데이터 | 근거 |
|---|---|---|
| **facebook/contriever-msmarco** (기본) | BERT-base → 영어 Wikipedia + CCNet 비지도 대조학습 → MS MARCO 파인튜닝 | [Contriever 논문](https://arxiv.org/abs/2112.09118), [GitHub](https://github.com/facebookresearch/contriever) |
| intfloat/e5-small-v2 (`--model`로 선택) | CCPairs(Reddit, StackExchange, Wikipedia, S2ORC, Common Crawl, 뉴스 등) → MS MARCO, NQ, NLI | [E5 논문](https://arxiv.org/abs/2212.03533) |

검토 후 제외한 모델: nomic-embed-text(사전학습 데이터에 Amazon Reviews 포함), sentence-transformers `multi-qa-*`(Amazon QA 포함).

Contriever의 main 브랜치에는 `pytorch_model.bin`만 있어, Hugging Face 변환 봇이 같은 저장소에 올린 safetensors 버전(`refs/pr/2`, 가중치 동일)을 사용한다.

## 실행

Python 3.10–3.12 환경에서 압축을 푼다. 아래 명령은 압축을 푼 폴더에서 실행한다. 데이터가 다른 경로에 있으면 `--data`에 그 경로를 지정한다. 필요한 파일은 `catalog.json`, `train_gold.json`, `test_queries.json`이다.

```bash
python -m pip install -r requirements.txt
python retrieval.py --data data --quick --epochs 1 --output smoke_e5
python retrieval.py --data data --student-id YOUR_ID
```

`YOUR_ID`를 실제 학번으로 바꾼다. `--quick`은 축소 카탈로그와 일부 쿼리로 실행 흐름을 확인하며 `SMOKE_*.csv`를 생성한다. Kaggle에는 전체 실행에서 생성된 CSV를 사용한다. `--validate-only`는 학습 및 로컬 검증까지 실행한다.

CUDA를 사용할 수 있으면 자동으로 사용한다. 전체 카탈로그를 기본 모델과 각 학습 epoch의 모델로 각각 인코딩하므로 전체 실행에는 CUDA GPU를 권장한다. GPU 메모리가 부족하면 `--train-batch 4 --encode-batch 16`으로 줄일 수 있다. CPU에서도 작은 실행을 확인할 수 있다.

## 학습과 평가

1. 상품 ID 기준으로 train을 약 80% 학습, 10% 방식 선택, 10% 최종 검증으로 나눈다. 카탈로그 메타데이터는 전체 검색 후보로 사용한다.
2. 사전학습 인코더(기본 Contriever)로 리뷰와 상품을 각각 인코딩한다. 리뷰는 최대 320토큰을 본문별로 나누어 사용하고 상품은 제목·판매처·특징·설명 순으로 최대 192토큰을 사용한다.
3. 학습 구간에서 리뷰와 정답 상품을 양성 쌍으로 사용한다. 배치 내 다른 상품과 BM25 상위 오답을 함께 비교하고, softmax cross-entropy의 기울기로 **인코더 전체**를 업데이트한다.
4. 방식 선택이 끝나면 **train 전체(20,000개)로 처음부터 다시 학습**해 테스트 예측을 만든다(`--no-full-train`으로 끌 수 있음). 테스트 정답의 상당수가 train 상품으로 보이므로, 학습에서 빠진 상품이 없도록 하기 위함이다.
5. BM25, 문자 TF-IDF, 파인튜닝 전 인코더, 파인튜닝 후 인코더, 네 방식의 순위를 합친 RRF를 비교한다. 검증용 쿼리에서 파인튜닝 인코더의 Recall@10으로 체크포인트를 고르고, 같은 구간에서 가장 높은 Recall@10을 기록한 방식으로 최종 CSV를 만든다. 별도 holdout은 성능 확인에만 사용한다.

기본 출력은 `outputs_v2/` 아래에 생성된다(v1은 `outputs_e5/`).

- `학번_final.csv`는 검증으로 선택된 방식의 전체 테스트 예측이다.
- `ablation_*.csv`는 나머지 방식의 전체 테스트 예측이다. 선택된 방식의 CSV는 `학번_final.csv`로 저장된다.
- `metrics.json`에는 선택된 방식, epoch, 로컬 Recall@10이 기록된다.
- `finetuned_model/`에는 선택한 epoch의 인코더와 토크나이저가 저장된다.

## v2 (`improve-v2` 브랜치)

| 변경 | 내용 | 검증 |
|---|---|---|
| 2라운드 학습 | 기존 모델(`--init-model`, `--init-full-model`)에서 시작해, **그 모델이 헷갈리는 상품**(자기 순위 3~30위)을 BM25 오답과 합쳐 hard negative로 사용. 쿼리당 hard negative 1 → 2개 | tune 점수가 시작 모델(epoch 0)보다 오를 때만 채택 |
| 점수 가중합 결합 | 채널별 점수를 쿼리마다 z-score로 바꿔 가중합. 가중치는 tune split에서 Recall@10 기준 좌표 상승법으로 탐색 | v1의 RRF(고정 가중치)와 같은 실행 안에서 비교, 더 나은 쪽을 선택 |
| 카테고리 채널 | 리뷰 → 카테고리, 상품 메타데이터 → 카테고리 분류기(TF-IDF + 로지스틱). 점수 = log(P_리뷰 · P_상품). 라벨 있는 상품은 out-of-fold 예측 사용 | tune/holdout |
| Kaggle 전용 변형 | `variant_neighbor_w*.csv`: test 리뷰와 train 리뷰 묶음의 유사도 채널 추가. `variant_dualsoftmax.csv`: 여러 test 쿼리가 같은 상품을 원할 때 더 강하게 원하는 쪽에 배정 | 로컬 검증 불가(tune/holdout 정답은 train 상품이 아님) → Kaggle로 비교 |

실행 (SageMaker, v1 결과물 재사용):

```bash
!OMP_NUM_THREADS=4 nice -n 10 python retrieval.py --data data --student-id 학번 \
    --init-model outputs_e5/finetuned_model --init-full-model outputs_e5/full_model \
    --negatives model --epochs 2 --learning-rate 1e-5 \
    --cache-dir outputs_e5/cache --output outputs_v2 > run_v2.log 2>&1
```

- `outputs_v2/학번_final.csv`: tune에서 가장 좋은 방식(보통 `fused`)
- `outputs_v2/ablation_*.csv`: 채널별, RRF 결과
- `outputs_v2/variant_*.csv`: Kaggle 비교용
- `outputs_v2/metrics.json`: epoch별 tune 점수, 방식별 tune/holdout Recall@10, 결합 가중치
- 중단되면 `--predict-from outputs_v2/full_model --init-model outputs_e5/finetuned_model`을 붙여 같은 명령을 다시 실행한다(인코딩·순위 계산 결과를 재사용).

## 결과

| 버전 | 모델 | holdout R@10 (hybrid) | Kaggle public R@10 |
|---|---|---|---|
| 초기 버전 (`0659c19`) | e5-small-v2, BM25 기본값, 배치 8 | – | 0.62 |
| **`kaggle-0.6645` 태그** | contriever-msmarco, BM25 튜닝, 배치 64, train 전체 재학습 | **0.6245** | **0.6645** |

`kaggle-0.6645` holdout Recall@10 (방식별): BM25 0.475 · 문자 TF-IDF 0.341 · 사전학습 0.411 · 파인튜닝 0.578 · **RRF 0.6245 (선택)**

## 변경 이력

| 변경 | 근거 |
|---|---|
| BM25 `k1=1.2, b=0.75` → `k1=8.0, b=1.0` | 2,000개 검증 쿼리에서 BM25 단독 R@10 0.294 → 0.453, R@100 0.610 → 0.812 |
| 학습 배치 8 → 64, epoch 2 → 3, warmup + linear decay | 배치 내 오답 수 증가 (contrastive 학습) |
| 최종 모델을 train 전체로 재학습 | 학습에서 빠지던 20% 상품도 임베딩 학습 |
| 기본 모델 e5-small-v2 → contriever-msmarco | 학습 데이터 출처가 가장 명확함 (Honor Code) |
| `top()` 메모리 누수 수정 | `argsort(...)[:k]`가 5만 개짜리 배열 전체를 붙잡아 test 예측에서 약 37GB 사용 → 30GB 인스턴스가 다운됨 |
| `--predict-from`, `--cache-dir`, 순위 계산 체크포인트 | 중단된 실행을 학습 없이 이어서 예측 |

## AWS SageMaker에서 실행 (수업 환경: ml.g6.2xlarge, NVIDIA L4)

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
# 전체 실행: 검증용 학습 → train 전체 재학습 → 예측 (약 3시간)
!OMP_NUM_THREADS=4 nice -n 10 python retrieval.py --data data --student-id 학번 --cache-dir outputs_e5/cache > run.log 2>&1
# 학습된 모델로 예측만 다시 (중단됐을 때)
!OMP_NUM_THREADS=4 nice -n 10 python retrieval.py --data data --student-id 학번 --predict-from outputs_e5/full_model --fixed-method hybrid --cache-dir outputs_e5/cache > predict.log 2>&1
```

출력을 파일로만 보내면 Jupyter 화면 부담이 적다. 진행 상황은 `run.log`를 열거나 Terminal에서 `tail -f run.log`로 본다.
