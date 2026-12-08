# Autoresearch 하네스 (DATA304 기말 프로젝트)

에이전트(Claude Code)가 가설 → 코드 수정 → 실험 → 고정된 검증 지표로 채택/기각 → 다음 가설을 자율적으로
반복하는 구조입니다. [karpathy/autoresearch](https://github.com/karpathy/autoresearch)의 설계 원칙(잠긴 평가,
연구 지침 파일, 단순성 기준)과 [drivelineresearch/autoresearch-claude-code](https://github.com/drivelineresearch/autoresearch-claude-code)의
운영 장치(검증된 상태 기록, 노이즈 기준 채택 규칙, 예산, 작업일지)를 이 과제에 맞게 합쳤습니다.
`vendor/ar_state.py`는 driveline 저장소의 파일(MIT 라이선스, `vendor/LICENSE-autoresearch-claude-code`)입니다.

## 데이터 격리 구조

과제 규정상 리뷰 원문·요약·재작성본은 외부 LLM 서비스에 보낼 수 없습니다. 그래서 에이전트는 데이터가 있는
SageMaker에 직접 접근하지 않습니다.

```
에이전트 (데이터 없음)                      GitHub (비공개 저장소)                 SageMaker (데이터 있음)
 코드 수정 → commit, tag arx/<id> ──────▶  ar/queue: queue/<id>.json  ──────▶  worker.py: 코드만 체크아웃해 실행
                                                                              ↓ 잠긴 evaluate.py로 채점
 숫자 결과만 읽음 ◀──────────────────────  ar/results: results/<id>.json ◀──  firewall.py: 숫자·버전·오류 위치만 통과
```

- 실행 로그, 예측, 제출 파일은 SageMaker의 작업 폴더에만 남습니다.
- 결과 JSON에는 숫자, 라이브러리 버전, 그리고 충돌 시 예외 이름과 우리 코드의 파일·줄 번호만 들어갑니다.
  예외 메시지와 로그 문장은 데이터가 섞일 수 있어 보내지 않습니다.
- 잠긴 파일: `bench.py`(고정 분할·지표 정의), `evaluate.py`(채점), `firewall.py`, `worker.py`. 작업자는 자기
  복사본으로 채점하므로 실험 코드가 이 파일을 고쳐도 점수 계산은 바뀌지 않습니다.

## 고정 지표

`J = 0.54 × R@10(처음 보는 상품, holdout 2,000개) + 0.46 × R@10(정답 리뷰를 아는 대리 쿼리)` —
v6~v10에서 Kaggle 변화와 일치했던 정의입니다. 정의 전체는 `bench.py`, 채택 규칙은 `program.md`.

## SageMaker 설정 (사용자가 한 번만)

1. GitHub에서 이 저장소 전용 토큰을 만듭니다: Settings → Developer settings → Personal access tokens →
   Fine-grained tokens → Repository access: `20262r0136data30400`만 → Permissions: Contents **Read and write**.
2. SageMaker에서 conda_pytorch_p310 노트북을 열고 셀을 순서대로 실행합니다 (아래 "작업자 시작" 셀).
   토큰은 입력 창에만 넣고, 대화나 코드에 붙여넣지 마세요.
3. 작업자가 돌고 있는 동안 인스턴스를 켜 두면 됩니다. 브라우저는 닫아도 됩니다.

작업자 로그(`/home/ec2-user/SageMaker/ar/worker.log`)에는 실행 번호와 점수만 찍힙니다. 각 실험의 `run.log`는
데이터 머신 밖으로 공유하지 마세요.

## 파일

| 파일 | 역할 |
|---|---|
| `program.md` | 연구 지침: 목표, 규칙, 예산, 채택 규칙, 연구 전략 (사람이 고치는 파일) |
| `bench.py`, `evaluate.py` | 잠긴 벤치마크 정의와 채점기 |
| `firewall.py`, `worker.py` | 잠긴 결과 검문과 SageMaker 작업자 |
| `client.py` | 에이전트 쪽: 실험 제출, 결과 조회, 상태 |
| `dashboard.py` | 결과표 `session/dashboard.md` 생성 |
| `session/` | 연구 기록: `autoresearch.md`(세션 요약), `autoresearch.jsonl`(검증된 실행 기록), `worklog.md`, `ideas.md`, `dashboard.md` |
| `../exp/run.sh` | 작업자가 실행하는 실험 진입점 (연구 코드) |
