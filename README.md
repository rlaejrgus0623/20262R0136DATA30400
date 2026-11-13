# 리뷰로 상품 검색하기

같은 상품의 리뷰 5개를 받아 카탈로그에서 상품 ID 10개를 검색한다. 기본 모델은 [intfloat/e5-small-v2](https://huggingface.co/intfloat/e5-small-v2)다. 첫 실행에서 모델 파일을 내려받고 리뷰 토큰화·임베딩·학습은 로컬에서 수행한다. 모델이 캐시되어 있거나 로컬 모델 경로를 사용한다면 `--local-files-only`를 붙일 수 있다.

과제는 공개 사전학습 모델 사용을 허용하되 Amazon 상품 데이터로 파인튜닝된 모델은 제외한다. [E5 논문](https://arxiv.org/abs/2212.03533) 4.1절에 공개된 지도학습 데이터는 MS MARCO, Natural Questions, NLI다. 다른 체크포인트로 바꿀 때도 그 모델의 학습 이력을 확인한다.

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
2. E5로 리뷰와 상품을 각각 인코딩한다. 리뷰는 최대 320토큰을 본문별로 나누어 사용하고 상품은 제목·판매처·특징·설명 순으로 최대 192토큰을 사용한다.
3. 학습 구간에서 리뷰와 정답 상품을 양성 쌍으로 사용한다. 배치 내 다른 상품과 BM25 상위 오답을 함께 비교하고, softmax cross-entropy의 기울기로 **E5 인코더 전체**를 업데이트한다.
4. BM25, 문자 TF-IDF, 파인튜닝 전 E5, 파인튜닝 후 E5, 네 방식의 순위를 합친 RRF를 비교한다. 검증용 쿼리에서 파인튜닝 E5의 Recall@10으로 체크포인트를 고르고, 같은 구간에서 가장 높은 Recall@10을 기록한 방식으로 최종 CSV를 만든다. 별도 holdout은 성능 확인에만 사용한다.

기본 출력은 `outputs_e5/` 아래에 생성된다.

- `학번_final.csv`는 검증으로 선택된 방식의 전체 테스트 예측이다.
- `ablation_*.csv`는 나머지 방식의 전체 테스트 예측이다. 선택된 방식의 CSV는 `학번_final.csv`로 저장된다.
- `metrics.json`에는 선택된 방식, epoch, 로컬 Recall@10이 기록된다.
- `finetuned_model/`에는 선택한 epoch의 인코더와 토크나이저가 저장된다.
