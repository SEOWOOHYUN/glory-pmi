# GLORY-PMI

**같은 GLORY 모델에서 뉴스 그래프의 이웃 선택만 바꾸는 실험 코드입니다.**
MIND-small과 Adressa-1week에 공통 실행기를 사용합니다. 원논문 성능 재현이나 PMI의 개선 효과가 이미 확인됐다는 주장은 하지 않습니다.

기반: [GLORY 공식 코드](https://github.com/tinyrolls/GLORY), commit `eff034653657486f630ff3061dcf5d7c4003a4c0` · [논문](https://arxiv.org/abs/2307.06576).
원저자 모델 파일은 수정하지 않았습니다. 데이터·GloVe·체크포인트·사용자별 예측은 Git에 올리지 않습니다.

## 브랜치와 팀 작업

| 브랜치 | 역할 |
|---|---|
| `main` | 원본 GLORY 기준점. 직접 커밋하거나 PR을 임의로 병합하지 않습니다. |
| `feat/pmi-neighbor-experiments` | 공통 전처리·학습·평가 코드와 README |
| `experiment/count` | 횟수 기반 이웃 선택 |
| `experiment/ppmi` | PPMI 기반 이웃 선택 |
| `experiment/shrunk-ppmi` | 신뢰도 수축 보정 PPMI |

실험 브랜치는 공통 코드에서 분기하고 `experiment.json`의 기본 방법만 다릅니다. 공통 수정은 공통 브랜치에 PR로 반영한 뒤 모든 실험 브랜치에 동일하게 적용합니다. 데이터셋마다 코드를 복제하지 않습니다. 명시적 `--method`는 브랜치 기본값보다 우선합니다.

```bash
git clone https://github.com/SEOWOOHYUN/glory-pmi.git
cd glory-pmi
git switch feat/pmi-neighbor-experiments
```

공통 브랜치 하나에서 `--method`로 세 방법을 모두 실행할 수 있습니다. **`main`만 받으면 실험 실행기가 없습니다.** 포크할 때 공통 실험 브랜치도 포함하세요. 기본 브랜치만 포크했다면 아래처럼 원본의 공통 브랜치를 가져올 수 있습니다.

```bash
# 자신의 포크를 clone한 폴더에서 실행 (upstream이 이미 있으면 remote add 생략)
git remote add upstream https://github.com/SEOWOOHYUN/glory-pmi.git
git fetch upstream feat/pmi-neighbor-experiments
git switch -c feat/pmi-neighbor-experiments upstream/feat/pmi-neighbor-experiments
git push -u origin feat/pmi-neighbor-experiments
```

기존 `experiment/*` 브랜치는 공통 수정이 자동 반영되지 않습니다. 이 보완 PR이 공통 브랜치에 병합된 뒤에는 그 브랜치를 사용하거나, 팀에서 공통 수정 커밋을 실험 브랜치에 반영하세요. 저장소에 명시적 LICENSE가 없으므로 포크 외 재배포·재사용 조건은 기반 GLORY 코드와 함께 확인해야 합니다.

## 실행 환경

학습 기준 환경은 **Linux, Python 3.11, CUDA GPU 1개**입니다. Mac/CPU에서는 그래프 분석·테스트를 실행할 수 있습니다. CUDA 전체 학습은 아직 이 작업 환경에서 검증하지 못했습니다. 데이터와 GloVe는 저장소에 포함되지 않으며 아래 단계에서 별도로 준비합니다.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
# NVIDIA 드라이버가 설치된 Linux CUDA 환경
nvidia-smi
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
python -m pip check
# 실제로 설치된 간접 의존성까지 기록해 모든 비교 실험에서 공유
python -m pip freeze > environment-lock.txt
export CUDA_VISIBLE_DEVICES=0
```

CUDA wheel 명령은 [PyTorch 2.8 공식 설치 안내](https://pytorch.org/get-started/previous-versions/#v280)에 따릅니다. 드라이버·GPU와 호환되는 wheel을 선택하세요. `requirements.txt`는 직접 의존성을 고정하지만 플랫폼별 전체 lock 파일은 아닙니다. CPU 테스트는 Python 3.9에서도 확인하며 CI는 Python 3.11을 사용합니다. Linux CPU 테스트는 위 CUDA 설치 줄 대신 `python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu`를 사용합니다. Apple Silicon은 `python -m pip install torch==2.8.0`을 사용하고, 학습은 CUDA 머신에서 실행하세요.

Colab에서는 GPU 런타임을 선택하고 Python 버전을 먼저 확인하세요. 설치 후 런타임을 재시작하고 저장소로 `%cd` 한 뒤 `%env CUDA_VISIBLE_DEVICES=0`을 적용합니다. 아래 셸 명령 앞에는 `!`를 붙입니다. 런타임 종료에 대비해 `--output`으로 마운트한 Drive 경로를 지정할 수 있습니다. 데이터 캐시는 동시에 쓰지 말고 실험을 순서대로 실행하세요.

## 데이터 준비

### MIND-small

[공식 MIND 페이지](https://msnews.github.io/)가 안내하는 경로에서 `MINDsmall_train.zip`, `MINDsmall_dev.zip`을 받습니다. 연결된 Hugging Face 미러는 로그인과 접근 동의가 필요할 수 있습니다. 인증 정보는 저장소에 넣지 않습니다.

```bash
python scripts/prepare_data.py mind-small \
  --train-zip data/downloads/MINDsmall_train.zip \
  --dev-zip data/downloads/MINDsmall_dev.zip
```

영어 단어 임베딩은 [Stanford GloVe](https://nlp.stanford.edu/projects/glove/)의 `glove.840B.300d.txt`를 `data/glove/glove.840B.300d.txt`에 둡니다.
공식 dev를 체크포인트와 λ 선택에 사용합니다. 전처리 호환용 `test/`는 dev 복사본이며 **독립 테스트가 아닙니다**. 실행기는 MIND-small의 `--split test`를 거부합니다.

### Adressa-1week

[NTNU 공식 데이터](https://reclab.idi.ntnu.no/dataset/)의 이용 조건을 확인하고 one-week 아카이브를 사용합니다.

```bash
mkdir -p data/downloads
curl -fL -C - https://reclab.idi.ntnu.no/dataset/one_week.tar.gz \
  -o data/downloads/one_week.tar.gz
python scripts/prepare_data.py adressa-1week \
  --archive data/downloads/one_week.tar.gz --seed 3407 --negatives 20
```

이 저장소의 명시적 시간 분할입니다. 원논문의 전처리를 정확히 복원했다는 의미는 아닙니다.

#### 음성 후보 추출 방식 (`--negative-sampling`)

기본값 `uniform`이 선언된 프로토콜이며 기존 결과와 바이트 단위로 동일합니다.

**문제:** 균등 추출은 인기도를 공짜 변별 신호로 남깁니다. Adressa에서 Head 기사가 전체 클릭의 99.28%를 차지하므로, 정답은 98.80%가 Head인데 균등 후보는 13.84%뿐입니다. **학습 인기도만으로 순위를 매겨도 day 5에서 AUC 0.9924가 나옵니다.** 과제가 "인기 기사 대 무작위 기사" 구분으로 환원되어, 뉴스 그래프가 설명할 몫이 남지 않고 이웃 선정 방식의 효과가 지표에 드러날 수 없습니다.

```bash
python scripts/prepare_data.py adressa-1week \
  --archive data/downloads/one_week.tar.gz --seed 3407 --negatives 20 \
  --negative-sampling popularity --output data/AdressaSmall-popmatched
```

`popularity`는 각 음성 후보를 **정답과 같은 인기도 구간**(impression 이전 누적 클릭 수의 log2 버킷)에서 뽑고, 해당 버킷이 부족할 때만 인접 버킷으로 확장합니다. 인기도는 주가 진행되며 다시 집계되고 impression 자신의 시각은 포함하지 않으므로 미래 클릭이 후보 구성에 새지 않습니다. 동일 시각의 클릭은 서로의 인기도에 기여하지 않습니다(이력 규칙과 동일).

#### ⚠️ 실측 결과 — 공짜 신호를 부분적으로만 제거합니다

인기도만 쓴 ranker의 AUC (0.5 = 공짜 신호 없음). 인기도 정의는 Head와 그래프 감사가 쓰는 것과 동일한 **train split 고유 독자 수**입니다.

| 추출 방식 | day 5 (train) | day 6 (val) | 매칭 품질 |
|---|---|---|---|
| `uniform` (기본) | 0.9924 | 0.6969 | — |
| 인기도 **비례** (미채택) | 0.5594 | 0.2839 | — |
| **`popularity` (매칭, 현 구현)** | **0.9278** | **0.3208** | 평균 버킷 거리 0.1882, 후보 미충족 0건 |

목표였던 0.5에 도달하지 못했고 val에서는 **부호가 뒤집힙니다.** 원인 두 가지를 실측으로 분리했습니다.

1. **버킷 내 크기 편향.** log2 버킷은 2배 폭입니다. 정답은 "클릭되었다"는 사실로 선택되므로 버킷 안에서 체계적으로 상위에 위치하는데, 음성은 버킷 안에서 균등 추출됩니다. 이 잔차만으로 AUC가 0.5를 크게 넘습니다.
2. **기사 나이가 누적 클릭 수와 섞입니다.** 버킷 1(이전 클릭 1회)에는 *갓 등장한 6일차 기사*와 *오래됐지만 아무도 안 읽은 기사*가 함께 들어갑니다. val 정답은 상당수가 6일차에 처음 등장해 train 인기도가 0인데 음성은 train 인기도가 1 이상이므로, 음성이 더 "인기 있어" 보여 AUC가 0.5 아래로 내려갑니다. 누적 클릭 수만으로 매칭하면 이 교란을 제거할 수 없습니다.

따라서 **현 구현은 그 자체로 연구 질문을 해결하지 못합니다.** 남은 선택지:

- 누적 클릭 수 대신 **클릭 속도**(첫 등장 이후 시간당 클릭)로 매칭하거나 기사 나이를 함께 층화 → 원인 2 해결
- 버킷 폭을 좁히거나 버킷 내에서 인기도 비례 추출 → 원인 1 해결
- **프로토콜을 바꾸지 않고**, 균등 후보를 유지한 채 정확도를 *인기도 단독 ranker 대비 증가분*으로 보고 → 공개 수치와의 비교 가능성을 유지하면서 "그래프가 인기도 위에 무엇을 더하는가"에 직접 답함

주의사항:

- **평가 프로토콜이 바뀝니다.** 공개된 GLORY 수치와 직접 비교할 수 없고, 같은 방식으로 준비한 arm끼리만 비교해야 합니다. Count를 같은 방식으로 다시 돌려 baseline으로 삼으세요.
- 매칭 품질이 `preparation.json`의 `matching_quality`에 남습니다 — `mean_bucket_distance`와 후보를 다 못 채운 impression 수. **버킷 거리가 작아도 위 1·2 때문에 공짜 신호가 남는다는 점을 유의하세요.**
- 행 순서가 전역 시간 순입니다(`uniform`은 사용자 순). `preparation.json`의 `row_order`에 기록됩니다. 두 방식의 impression ID는 서로 대응하지 않으므로 `compare_runs.py`로 교차 비교하지 마세요.
- 전처리 시간이 균등 추출보다 깁니다(실측 약 1분 30초 → 9분).

- CET 기준 2017-01-01~04는 초기 이력, 05일은 train, 06일은 val, 07일은 test입니다.
- 기사 ID·제목·사용자·시간이 있는 이벤트를 사용하며 동일 `(사용자, 기사, 시간)` 중복을 제거합니다.
- 각 대상 클릭의 이력에는 **엄격히 이전 시각**의 클릭만 포함합니다. 같은 시각의 클릭은 서로의 이력에 포함하지 않습니다.
- 그 시점 이전에 관측된 기사 중 이력과 정답을 제외하고 최대 20개 음성 후보를 샘플링합니다. 풀에 충분한 기사가 없으면 후보가 줄어듭니다. 이력이나 음성 후보가 없으면 제외하고 개수를 기록합니다.
- 후보는 한 번 만들어 모든 방법·학습 시드에서 공유합니다. 후보 생성 시드 3407과 모델 학습 시드를 구분하세요. 학습은 이 후보에서 `npratio=4`를 사용합니다.
- Norwegian 임베딩은 원본처럼 무작위 초기화하고 엔터티를 사용하지 않습니다. MIND는 GloVe와 엔터티를 사용합니다. 두 데이터셋의 절대 점수보다 **각 데이터셋 내 Count 대비 변화량**을 비교하세요.

전처리는 기존 출력 폴더를 덮어쓰지 않습니다. `preparation.json`에 원본 해시·분할·후보 생성 조건이 저장됩니다. `train/val/test` 각각 `news.tsv`, `behaviors.tsv`, `entity_embedding.vec`를 갖는 공통 형식입니다.

## 실행 전 점검과 첫 학습

데이터 준비 후 저장소 루트에서 실행하세요. 파일 누락·빈 파일, 의존성 import, CUDA/NCCL, GPU 연산을 점검합니다. 파일 전체의 내용이나 전체 학습의 메모리 요구량까지 검증하는 명령은 아닙니다.

```bash
python scripts/check_environment.py --dataset mind-small
# 또는
python scripts/check_environment.py --dataset adressa-1week
```

Mac/CPU에서는 `--cpu-only`로 GPU 점검을 제외할 수 있습니다. 이 결과는 CUDA 학습 성공을 뜻하지 않습니다. 별도 데이터 경로를 쓰면 점검과 실행 모두 같은 `--data-dir`을 지정하세요. 최초 토큰 전처리에는 NLTK `punkt`/`punkt_tab` 다운로드를 위한 인터넷 연결이 필요합니다.

먼저 2개 미니배치만 학습해 체크포인트·평가까지 이어지는지 확인할 수 있습니다.

```bash
python scripts/run_experiment.py --dataset mind-small --method count \
  --seed 3407 --prepare --max-steps 2 --output runs/mind-small-trial
```

이 명령은 **전체 전처리와 마지막 전체 validation을 포함**하므로 즉시 끝나는 테스트가 아닙니다. 시험 결과를 성능 비교에 사용하지 마세요. 성공하면 아래 정식 학습 명령을 사용합니다. 같은 데이터의 전처리를 이미 마쳤다면 정식 Count 실행에서 `--prepare`를 생략해도 됩니다. GPU 메모리가 부족하면 우선 오류를 확인하고, 배치 조건을 바꾸는 경우 모든 방법에 동일하게 적용해야 합니다.

## 먼저 확인할 것: 이웃이 실제로 바뀌는가?

GPU 없이 모든 방법과 λ를 한 번에 비교합니다.

```bash
python scripts/audit_graph.py \
  --behaviors data/MINDsmall/train/behaviors.tsv \
  --output runs/mind-graph.json --k 8
python scripts/audit_graph.py \
  --behaviors data/AdressaSmall/train/behaviors.tsv \
  --output runs/adressa-graph.json --k 8
```

Count, PPMI, shrinkage λ∈{1,5,20,100}의 이웃 평균 log 인기도, Head 비율, Count 대비 교체율, 1회 관측 간선 비율, 0점 fallback 비율을 기록합니다. 그래프 결과만으로 추천 정확도나 최종 추천 편향이 개선됐다고 결론 내리지 않습니다.

## RunPod 등 단독 GPU 머신에서 돌리기 (`scripts/run_runpod.sh`)

Colab 은 런타임이 반복해서 끊겨 장시간 학습에 적합하지 않았습니다. 브라우저 세션에 묶이지 않는 머신에서는 이 스크립트 하나로 끝납니다.

```bash
cd /workspace
git clone -b feat/pmi-edge-weighted-aggregation https://github.com/SEOWOOHYUN/glory-pmi.git
cd glory-pmi
nohup bash scripts/run_runpod.sh > /workspace/glory.log 2>&1 &
tail -f /workspace/glory.log
```

`nohup` 이 중요합니다. 없으면 SSH 연결이 끊길 때 학습도 같이 죽습니다(`tmux` 도 됩니다).

다운로드·전처리·검증 축소·그래프 감사·세 arm 학습·짝지은 비교까지 순서대로 수행하며, **모든 단계가 멱등**입니다. 중간에 끊겨도 다시 실행하면 `last.pt` 에서 이어지고, 이미 끝난 arm 은 건너뜁니다.

환경변수로 조정합니다(비교하는 arm 끼리는 반드시 같은 값이어야 합니다).

| 변수 | 기본값 | 설명 |
|---|---|---|
| `STORE` | `/workspace/glory-pmi-store` | 데이터·결과 위치. 영구 볼륨에 두세요 |
| `ARMS` | `count:none count:ppmi ppmi:none` | `method:edge_weight` 쌍, 실행 순서대로 |
| `EPOCHS` / `VAL_SKIP_EPOCHS` | `2` / `1` | `VAL_SKIP_EPOCHS < EPOCHS` 여야 합니다 |
| `VAL_STEPS` / `VAL_IMPRESSIONS` | `5000` / `50000` | 검증 간격과 검증 표본 크기 |
| `SKIP_INSTALL` | — | `1` 이면 의존성 설치를 건너뜁니다 |

**GPU 선택:** 이 작업은 GPU 를 다 쓰지 못합니다. 학습 데이터로더가 `num_workers=0` 이고
(`TrainGraphDataset` 이 worker 분할이 없는 `IterableDataset` 이라 올리면 샘플이 중복됩니다)
검증은 `batch_size=1` 이라 지연 시간에 묶입니다. T4 에서 약 10 it/s 였고, L4 급이면 충분합니다.
49,702 스텝 기준 arm 당 학습 약 83분 + 검증 6회 약 37분 = 약 2시간, 3 arm 에 약 6시간입니다.

## 시간 단위로 끊어서 학습하기 (`--time-budget`)

GPU를 한 번에 몇 시간씩 잡아둘 수 없을 때, 한 arm을 여러 번에 나눠 돌립니다.
`--time-budget <분>` 은 그 시간만큼 학습한 뒤 체크포인트를 쓰고 **정상 종료**합니다.
다음에 `--resume` 을 붙여 다시 실행하면 이어집니다.

```bash
# 60분 학습 후 저장하고 종료
python scripts/run_experiment.py --dataset adressa-1week --method count \
    --edge-weight ppmi --data-dir <데이터> --output <런디렉터리> \
    --epochs 2 --val-skip-epochs 1 --val-steps 5000 --time-budget 60

# 다음 조각 (길이는 달라도 됩니다)
python scripts/run_experiment.py ... --time-budget 90 --resume
```

조각 길이는 조각마다 달라도 됩니다. `--time-budget` 은 재개 서명에 들어가지 않기 때문입니다.

**`--max-steps` 로 끊으면 안 됩니다.** `max_steps` 는 재개 서명의 일부라
(`src/main.py`), 조각마다 값이 달라지면 다음 `--resume` 이 서명 불일치로 실패합니다.
`--max-steps` 는 한 번에 끝내는 소규모 시험용입니다.

시간은 그 조각의 **첫 미니배치부터** 셉니다. 재개할 때 데이터로더를 에폭 시작부터
되감는 시간이 예산을 먹지 않게 하기 위해서입니다. 되감지 않고 예산만 흐르면
아무것도 학습하지 못한 채 같은 자리에 머무는 조각이 무한히 반복될 수 있습니다.
따라서 조각의 실제 소요 시간은 `되감기 + 예산` 이고, 에폭 안에서 뒤로 갈수록
되감기가 길어집니다. 조각은 길수록 효율적입니다.

주피터에서 돌릴 때는 `notebooks/RunPod_Adressa_1week.ipynb` 의 5번 셀을 반복
실행하면 됩니다. 끝나지 않은 첫 arm을 알아서 골라 이어서 돌립니다.

## PMI를 선택이 아니라 영향력으로 (`--edge-weight`)

상류 GLORY는 `GatedGraphConv(aggr='add')`를 **`edge_weight` 없이** 호출합니다. 그래서 상위 8개에 뽑히고 나면 1회 관측된 전이와 500회 관측된 전이가 **똑같은 메시지**를 보냅니다. PMI는 순위에만 들어가고 집계에는 전혀 들어가지 않습니다.

MIND-small 실측이 그 결과를 보여줍니다. Count→PPMI로 바꾸면 상위 8칸의 42.49%가 교체되고 모델이 실제로 보는 2-hop 서브그래프 노드의 88%가 달라지는데도, 검증 AUC는 −0.000601 (95% CI [−0.001528, +0.000325]) 움직입니다. 입력을 거의 다 바꿨는데 출력이 안 움직입니다.

`--edge-weight`는 같은 점수를 **정규화해 메시지에 곱합니다.** 점수는 `neighbor_scoring.score_edges`가 쓰는 것과 동일한 값이라 순위와 가중치가 어긋날 수 없습니다. 각 점수를 그 목적지로 들어오는 점수 합으로 나누므로 `aggr='add'`가 가중 평균이 되고, 활성값 크기가 비가중 경로와 같게 유지됩니다. 정규화는 전체 그래프 기준이라 간선의 영향력이 "어느 사용자가 끌어왔는지"가 아니라 전역 그래프의 속성이 됩니다. 들어오는 점수가 전부 0인 노드는 균등 1/in-degree로 되돌아가 그 노드에서는 비가중 동작을 정확히 재현합니다.

```bash
# 선택은 상류 그대로 두고 '가중치만' 바꾸는 arm — 효과를 분리해 측정합니다
python scripts/run_experiment.py --dataset adressa-1week   --method count --edge-weight ppmi --seed 3407 --val-steps 5000

# 선택과 가중치를 모두 PMI로
python scripts/run_experiment.py --dataset adressa-1week   --method ppmi --edge-weight ppmi --seed 3407 --val-steps 5000
```

**실험 설계상 중요:** `--method`와 `--edge-weight`는 서로 다른 것을 바꿉니다. 이미 "선택만 바꾸면 효과가 없다"는 결과가 나왔으므로, 새 가설을 깨끗하게 시험하는 arm은 **선택을 `count`로 고정하고 `--edge-weight`만 바꾸는 쪽**입니다. 둘을 동시에 바꾸면 어느 쪽이 작용했는지 분리할 수 없습니다.

실제 그래프에서 가중치가 영향력을 어떻게 재분배하는지(전체 간선 가중치 합 중 Head 기사에서 출발하는 비율):

| `--edge-weight` | MIND-small | Adressa-1week |
|---|---|---|
| `count` | 0.7967 | 0.7834 |
| `ppmi` | 0.7562 | 0.7404 |
| `shrunk_ppmi` λ=5 | 0.7602 | 0.7489 |
| `shrunk_ppmi` λ=20 | 0.7616 | 0.7528 |

주의사항:

- 기본값 `none`은 상류 계산을 그대로 재현합니다. 모듈 트리도 바꾸지 않았으므로 **가중치 도입 이전에 학습한 체크포인트가 그대로 로드됩니다.**
- `edge_weight`는 `none`이 아닐 때만 `checkpoint_signature`에 기록됩니다. 기존 비가중 실행의 체크포인트·resume 파일은 서명이 그대로 일치합니다.
- 디스크의 정수 간선 횟수는 수정하지 않습니다. 가중치는 로드 시점의 메모리 텐서에만 적용되고, 이웃 순위는 저장된 `.pt`에서 다시 계산되므로 선택과 가중치가 불일치할 수 없습니다.
- 결과 폴더 이름에 `-w<방식>`이 붙어 비가중 실행과 구분됩니다.
- **아키텍처 동작이 바뀌는 변경입니다.** 스펙(`docs/superpowers/specs/2026-11-21-pmi-design.md`)은 "신경망에 PMI를 곱하지 않고 이웃 순서만 바꾼다"고 선언했으므로, 이 arm은 별도 기여로 표시하고 기존 재정렬 arm과 나란히 보고해야 합니다.

## 같은 조건으로 학습하기

아래 명령에서 **`--dataset`만 바꾸면** 같은 실험을 다른 데이터셋에서 실행합니다.

```bash
python scripts/run_experiment.py --dataset mind-small --method count --seed 3407 --prepare
python scripts/run_experiment.py --dataset mind-small --method ppmi --seed 3407
python scripts/run_experiment.py --dataset mind-small --method shrunk_ppmi --lambda 5 --seed 3407

python scripts/run_experiment.py --dataset adressa-1week --method count --seed 3407 --prepare
python scripts/run_experiment.py --dataset adressa-1week --method ppmi --seed 3407
python scripts/run_experiment.py --dataset adressa-1week --method shrunk_ppmi --lambda 5 --seed 3407
```

첫 실행이나 원본 데이터 변경 후에는 `--prepare`를 사용합니다. 기존 전처리의 데이터 해시가 확인되지 않거나 달라지면 재생성을 요구합니다. seed별 behavior 캐시도 원본 behavior 해시·seed·음성 샘플 수·GPU 분할 수를 확인하므로, 다른 seed로 돌아가도 오래된 샘플을 재사용하지 않습니다. 메타데이터 없는 예전 behavior 캐시는 한 번 다시 생성합니다. 실패한 실행 폴더를 덮어쓰지 않으므로 재시도는 `--output runs/새이름`을 지정하세요. `--dry-run`은 준비된 TSV에서 실행 명령만 확인합니다. `--max-steps`를 사용하면 기본 결과 폴더에 `-trial<횟수>`가 붙어 정식 실행과 구분됩니다. 캐시와 체크포인트는 본인이 생성한 신뢰할 수 있는 파일만 사용하세요.

| 공통 조건 | 값 |
|---|---|
| 배치 / gradient accumulation | 16 / 2 |
| optimizer / 학습률 | Adam / 0.0002 |
| 최대 epoch / 조기 종료 | 기본 5, `--epochs` 로 변경 / validation AUC 5회 연속 미개선 |
| 검증 | 기본 2 epoch 이후 1,000 미니배치마다 + 마지막 미니배치 (`--val-skip-epochs`, `--val-steps`) |
| seed | 기본 3407, 최종 비교는 3407·2024·42 권장 |
| 이웃 / hop / 그래프 | 8 / 2 / directed consecutive |
| 학습 음성 샘플 수 / dropout | 4 / 0.2 |
| 모델 선택 | validation AUC |

기울기는 원본 코드처럼 **미니배치 평균 loss를 두 번 합산**합니다. loss를 2로 나누지 않으므로 일반적인 평균 loss 배치 32와 완전히 같다고 설명하면 안 됩니다. 모든 방법에 같은 동작을 적용합니다. 마지막 남은 누적 기울기도 업데이트합니다.

`--epochs` 와 `--val-skip-epochs` 는 기본값(5 / 2)을 그대로 두면 상류 일정과 동일합니다. 예산을 줄일 때는 **`--val-skip-epochs` 를 `--epochs` 보다 작게** 두어야 합니다 — 같거나 크면 마지막 미니배치에서 한 번만 검증해 선택할 체크포인트가 없고, 실행기가 이를 거부합니다.

Adressa-1week 실측(2026-11-29)에 근거한 축소 예시입니다. step 50,000(2 epoch 직후) 검증이 AUC 0.8867 로 가장 높았고 다음 55,000 에서 0.8455 로 떨어졌습니다. 다만 그 50,000 은 **처음 측정한 지점**이지 최대점이 입증된 것은 아니므로, `--val-skip-epochs 1` 로 낮춰 25k~45k 구간도 함께 봅니다(이전 실행은 그 구간을 측정하지 않았습니다).

```bash
python scripts/run_experiment.py --dataset adressa-1week \
  --method count --edge-weight none --seed 3407 \
  --epochs 2 --val-skip-epochs 1 --val-steps 5000
```

`--epochs` 는 `max_steps` 를 바꾸고 `max_steps` 는 resume 서명에 들어갑니다. 따라서 **예산이 다르면 기존 `last.pt` 로 재개할 수 없습니다.** 결과 폴더 이름을 예산별로 구분해 두면 서명 불일치로 죽는 일을 피할 수 있습니다.

같은 seed끼리 Count↔PPMI↔보정 PPMI를 비교합니다. λ는 1·5·20·100 전체를 validation에서 평가하고 선택 기준을 고정합니다. 최종 판단은 최소 3개 학습 시드의 평균과 변동을 함께 봅니다. 별도 seed로 후보를 다시 만들지 마세요.

## 저장 결과와 평가

각 `runs/<dataset>-<method>-lambda<값>-seed<값>/`에 다음을 남깁니다.

- `manifest.json`: 명령, 데이터 SHA-256, Git commit, 미커밋 변경 여부, seed.
- `config.yaml`: 해석된 전체 설정.
- `checkpoints/*_best.pth`, `best_step.txt`: 최고 validation AUC 모델과 선택 시점.
- `val-best.json`: AUC, MRR, nDCG@5/@10, Top-10 Head 비율과 후보 대비 증가량.
- `val-best.jsonl`: impression/user ID, 후보, 정답, 점수, 지표. 비교용이며 외부에 공개하지 않습니다.
- `val-latest.*`: 마지막 검증 결과. best와 혼동하지 마세요.

Adressa의 λ·모델 선택이 끝난 후 선택된 체크포인트로 test를 **한 번** 평가합니다. `--method`, `--lambda`, `--seed`는 해당 체크포인트와 일치해야 합니다.

```bash
python scripts/run_experiment.py --dataset adressa-1week \
  --method shrunk_ppmi --lambda 5 --seed 3407 --split test \
  --checkpoint runs/adressa-1week-shrunk_ppmi-lambda5-seed3407/checkpoints/GLORY_AdressaSmall_best.pth
```

두 실행의 **같은 split·seed·후보 집합**을 비교하세요. 아래는 MIND validation 예입니다.

```bash
python scripts/compare_runs.py \
  --baseline runs/mind-small-count-lambda5-seed3407/val-best.jsonl \
  --treatment runs/mind-small-shrunk_ppmi-lambda5-seed3407/val-best.jsonl \
  --output runs/mind-paired-seed3407.json
```

차이는 treatment−Count입니다. 사용자 단위 paired bootstrap 2,000회로 impression 평균 차이의 95% 구간을 계산합니다. 반복 사용자의 상관을 보존하지만 **학습 시드 변동이나 validation 선택 편향까지 제거하지는 않습니다**. 후보/정답/사용자가 다르면 비교를 거부합니다.

## 구현된 비교의 정확한 의미

전이는 원본 GLORY와 동일하게 **학습 TSV에서 사용자별 첫 행의 이력**만 사용합니다. 모든 행의 중복 이력을 합산하지 않습니다. `i→j` 간선에서 `cᵢⱼ`, 출발합 `oᵢ`, 도착합 `dⱼ`, 총전이 `N`을 계산합니다.

```text
Count       = c_ij
PPMI        = max(0, log(c_ij * N / (o_i * d_j)))
Shrunk PPMI = c_ij / (c_ij + lambda) * PPMI
```

원본 모델은 j의 **들어오는 이웃 i**를 선택합니다. 이를 유지하며 신경망에 PMI를 곱하지 않고 이웃 순서만 바꿉니다. 원래 정수 간선 횟수와 엔터티 그래프를 보존합니다. 점수 동률은 횟수, 다시 동률이면 원래 간선 순서로 결정합니다. 양수 점수가 모자라면 0점 간선을 횟수순으로 채우며, 없는 간선을 만들거나 padding을 이웃 통계에 넣지 않습니다.

인기도는 모든 학습 이력과 학습 positive 후보에 등장한 **서로 다른 사용자 수**입니다. 양의 인기도를 가진 기사 중 상위 ceil(20%)가 Head이며 동률은 기사 ID로 고정합니다. 학습에서 보지 못한 기사는 0/비Head입니다. 그래프는 선택된 슬롯 기준 평균과 노드별 평균을 모두 저장합니다.

평가 지표는 impression 평균입니다. Top-10은 후보가 부족하면 `min(10, 후보수)`를 씁니다. 후보≤10이면 Head 증가량은 항상 0이므로 후보>10 부분집합 지표도 따로 보고합니다. 단일 정답 클래스만 있는 impression의 AUC는 제외하고 유효 개수를 남깁니다. MRR은 MIND 방식으로 모든 positive의 reciprocal rank 평균이며, 점수 동률은 입력 후보 순서를 유지합니다. 빈 이력은 모든 방법에서 일관되게 제외합니다.

**효과 판단:** 이웃 Head 집중 감소 → 추천 Head 집중 감소 → 정확도 변화 순서로 확인합니다. 정확도의 신뢰구간이 0을 포함한다는 사실만으로 “정확도 유지”를 입증할 수 없습니다. 유지 주장을 하려면 실험 전에 허용 하락폭을 정하고 비열등성을 검토하세요. MIND dev는 탐색적 검증 결과로 표시합니다. Adressa 음성 후보는 실제 노출 로그가 아니므로 MIND와 Head 비율을 직접 비교하지 않습니다. 측정 대상은 관측 클릭 인기도 집중이며 인과적 편향 제거가 아닙니다.

## 개발 검증

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
python -m compileall -q src scripts tests
git diff --check
```

테스트는 수식·fallback·캐시 분리·빈 이력·시간 분할·공통 실행 설정·paired 비교와 두 데이터셋 모델의 합성 CPU 순전파/역전파/평가를 확인합니다. 실제 CUDA 학습 성공이나 PMI 효과를 보증하는 테스트는 아닙니다. NRMS/LSTUR 추가 학습은 현재 구현 범위에 포함하지 않았습니다.
