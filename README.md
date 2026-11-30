# 과제 - 신경망을 이용한 손글씨 숫자 인식 

딥러닝 프레임워크 없이 NumPy로 2층 신경망의 핵심 계산을 직접 구현하는 교육용 과제입니다.

목표는 MNIST 정확도 경쟁이 아닙니다. 다음 흐름을 코드, 수식, 배열 shape으로 설명하고 핵심 forward/backward 계산을 직접 작성하는 것이 목표입니다.

```text
입력 -> Affine -> ReLU -> Affine -> logits -> Softmax + Cross Entropy
     <-   dx   <-  dx  <-   dx   <- gradient

Forward -> Loss -> Backward -> Update
```

세부 과제 안내는 함께 배포된 과제 문서 「과제 - 신경망을 이용한 손글씨 숫자 인식」을 먼저 읽으세요.

## 빠른 시작

```bash
conda create -n mnist-nn python=3.12 -y
conda activate mnist-nn
pip install -r requirements.txt
python download_mnist.py

pytest tests/ -v
python tools/selfcheck.py --day 1
```

처음 전체 테스트가 실패하는 것은 정상입니다. 현재 Day의 TODO를 직접 구현하고 해당 테스트부터 통과시키세요.

모든 명령은 프로젝트 루트(`README.md`가 있는 폴더)에서 실행합니다.

### Mac

1. [Miniconda](https://docs.conda.io/en/latest/miniconda.html)를 설치합니다. Apple Silicon은 `arm64`, Intel Mac은 `x86_64` 설치 파일을 선택합니다.
2. 터미널을 새로 열고 위 "빠른 시작" 명령을 순서대로 실행합니다.

### Windows

1. [Miniconda](https://docs.conda.io/en/latest/miniconda.html) Windows 설치 파일을 설치합니다.
2. 시작 메뉴에서 **Anaconda Prompt (miniconda3)** 를 열고 프로젝트 폴더로 이동합니다.
   ```bat
   cd C:\path\to\mnist-lab
   ```
3. 위 "빠른 시작" 명령을 순서대로 실행합니다. PowerShell에서 `conda activate`가 동작하지 않으면 `conda init powershell` 실행 후 터미널을 다시 엽니다.

### Colab

`mnist_lab.ipynb`를 Colab에서 열고 맨 위 환경설정 셀을 실행하면 저장소 URL과 GitHub token을 묻습니다. 저장소 URL은 `https://github.com/USERNAME/mnist-lab`처럼 입력하고, 공개 저장소라면 token 입력란에서 Enter를 누릅니다.

### 데이터

`python download_mnist.py`가 MNIST를 `data/mnist.npz`에 저장합니다. 노트북이나 `load_mnist()`를 처음 실행할 때도 파일이 없으면 자동으로 내려받습니다. `data/mnist.npz`는 `.gitignore`에 포함되어 있으므로 commit하지 않습니다.

## 직접 구현하는 범위

| Day | 파일 | 구현 대상 |
| ---: | --- | --- |
| 1 | `src/layers.py` | `Affine.forward` |
| 1 | `src/activations.py` | `ReLU.forward` |
| 1 | `src/losses.py` | `SoftmaxWithLoss.forward` |
| 2 | `src/losses.py` | `SoftmaxWithLoss.backward` |
| 2 | `src/activations.py` | `ReLU.backward` |
| 2 | `src/layers.py` | `Affine.backward` |
| 3 | `src/optimizers.py` | `SGD.update` |
| 3 | `src/training.py` | `train()`의 Forward, Loss, Backward, Update 연결 |

`TwoLayerNet`, 데이터 처리, 미니배치, Adam, BatchNorm, Dropout, gradient check, 평가와 그래프 코드는 제공됩니다. 제공 코드를 다시 작성할 필요는 없지만 핵심 함수가 어디서 호출되는지는 읽어야 합니다.

## 3일 진행

| Day | 주제 | 주요 검증 |
| ---: | --- | --- |
| 1 | Forward, logits, loss | 작은 배열 값, shape, 초기 loss |
| 2 | Backward와 chain rule | backward 실제 값, gradient check |
| 3 | SGD와 end-to-end 학습 | Synthetic Smoke, 전체 테스트, MNIST baseline 1회 |

- 정확도 임계값과 learning-rate·optimizer·hidden-size 비교는 필수가 아닙니다.
- 테스트를 빨리 통과했다면 추가 실험보다 수식, shape, 중간값, gradient 흐름을 먼저 설명하세요.
- 실제 MNIST에서는 고정 baseline을 한 번 실행해 loss 감소와 관찰 정확도만 기록합니다.

## AI 활용

AI는 수식과 shape 설명, NumPy API 확인, 자신이 작성한 코드의 오류 메시지 해석에 사용할 수 있습니다. TODO 함수 전체 구현이나 테스트 정답 코드를 생성해 붙여 넣는 용도로 사용하지 않습니다. 받은 설명은 작은 배열, 단위 테스트, gradient check 중 하나로 직접 검증하고 `LEARNING_LOG.md`와 `REPORT.md`에 기록합니다.

## 완료 기준

```bash
python tools/selfcheck.py --all
```

다음을 모두 완료하면 과제를 마친 것입니다.

- 전체 테스트와 gradient check 통과
- Synthetic Smoke에서 loss 감소와 parameter 변화 확인
- MNIST baseline 1회 실행과 loss 변화 기록
- `REPORT.md`와 AI·참고 기록 작성
- 핵심 계산을 코드 없이 수식과 shape으로 설명

높은 정확도나 여러 설정 실험은 완료 기준이 아닙니다.

---

# 발표 자료

『밑바닥부터 시작하는 딥러닝』 3~6장을 공부하며 손글씨 숫자를 분류하는 2층 신경망을 NumPy로 만들고 학습시켰습니다. 프로젝트의 전체 흐름, 공부하면서 가장 오래 막혔던 손실 함수, 그리고 학습한 모델의 결과 순서로 정리했습니다.

## 1. 프로젝트 흐름

손글씨 이미지 한 장(28×28 = 픽셀 784개)을 넣으면 0~9 중 어떤 숫자인지 맞히는 신경망입니다. 신경망 학습은 아래 네 단계를 미니배치(128장)마다 반복하는 과정입니다.

```text
이미지 x (B, 784)
  │
  ├─ ① 예측     Affine → ReLU → Affine              → 점수 logits (B, 10)
  ├─ ② 손실     Softmax → Cross Entropy             → 손실 (스칼라)
  ├─ ③ 기울기   출력 쪽부터 거꾸로 계산 (Backward)   → 모든 가중치의 기울기
  └─ ④ 갱신     가중치 ← 가중치 − 학습률 × 기울기
       │
       └─ 다음 미니배치로 ①부터 반복
```

| 단계 | 공부한 핵심 | 구현 | 확인한 것 |
| --- | --- | --- | --- |
| ① 예측 | 층 사이의 계산은 행렬 곱 `x·W + b` 한 번이고, ReLU는 0 이하를 0으로 만든다 | `Affine.forward`, `ReLU.forward` | `(B, 784) → (B, 128) → (B, 10)` |
| ② 손실 | 소프트맥스가 점수를 합 1인 확률로 바꾸고, 손실은 −log(정답 확률)의 평균이다 | `SoftmaxWithLoss.forward` | 학습 전 손실 2.44 (이론값 ln 10 = 2.30 근처) |
| ③ 기울기 | 연쇄법칙으로 출력 쪽부터 거꾸로 계산한다. 출력층의 기울기는 `(확률 − 정답) / B` | 각 층의 `backward` | 수치 미분과의 최대 상대 오차 2.07e-09 |
| ④ 갱신 | 기울기의 반대 방향으로 학습률만큼 옮기면 손실이 줄어든다 | `SGD.update` | 갱신을 반복하면 손실 감소 |
| 반복 | 미니배치마다 ①~④를 반복한다 | `train()` | MNIST 10 epoch 학습 |

제공 코드: `TwoLayerNet`, He 초기화, Adam

<details>
<summary>① 예측: 코드와 손계산</summary>

```text
x (B, 784) ─Affine→ (B, 128) ─ReLU→ (B, 128) ─Affine→ logits (B, 10)
```

- ReLU: `[-2, -0.5, 0, 0.5, 2]` → `[0, 0, 0, 0.5, 2]` (0도 막힘)
- logits는 범위와 합에 제한이 없는 점수입니다. 확률은 ② 손실 단계의 소프트맥스가 만듭니다.

</details>

<details>
<summary>② 손실: 코드와 손계산</summary>

행마다 최댓값을 빼서 exp가 너무 커지지 않게 합니다. 최댓값을 빼도 소프트맥스 결과는 같습니다.

```python
# src/losses.py
row_max = np.max(logits, axis=1, keepdims=True)   # (B, 1)
exp_logits = np.exp(logits - row_max)
```

- logits `[[1000, 1001, 1002], [0, 1, 2], [0, 0, 0]]`, 정답 `[2, 0, 1]`
  - 1행과 2행의 확률이 모두 `[0.09, 0.2447, 0.6652]` → 최댓값을 빼도 결과가 같음
  - 손실 = `(−ln 0.6652 − ln 0.09 − ln 0.3333) / 3 ≈ 1.3046`
- 모든 logits가 0이면 확률이 모두 1/10 → 손실 = ln 10 ≈ 2.3026

</details>

<details>
<summary>③ 기울기: 계산 순서, 손계산, 검증</summary>

```text
손실 → SoftmaxWithLoss.backward → dlogits (B, 10)
     → Affine 2 backward        → dW2, db2, dx (B, 128)
     → ReLU backward            → dx (B, 128)   예측 때 0 이하였던 위치는 0
     → Affine 1 backward        → dW1, db1
```

출력층의 기울기는 정답 칸에서만 1을 빼고 B로 나눈 값입니다. 정답 점수는 올리고 오답 점수는 내리는 방향입니다.

| 확률 | 정답 칸에서 1 빼기 | B = 2로 나누기 |
| --- | --- | --- |
| `[0.1, 0.2, 0.7]` (정답 2) | `[0.1, 0.2, −0.3]` | `[0.05, 0.1, −0.15]` |
| `[0.5, 0.3, 0.2]` (정답 0) | `[−0.5, 0.3, 0.2]` | `[−0.25, 0.15, 0.1]` |

기울기의 shape은 원래 값과 같습니다. 예: `dW1` `(784, 128)` = `W1`, `db1` `(128,)` = `b1`, `dx` `(B, 784)` = `x`

**검증: 수치 미분으로 역전파 결과를 확인**

| 비교 대상 | 계산 방법 |
| --- | --- |
| 수치 미분 | 가중치를 ±h만큼 바꿔 `(L(w + h) − L(w − h)) / 2h` |
| 오차역전파 | `backward`가 계산한 기울기 |

수치 미분은 느리지만 정의 그대로 계산하므로, 역전파 결과가 맞는지 확인하는 데 씁니다. 최대 상대 오차는 2.07e-09로 허용 기준 1e-6보다 충분히 작습니다. (seed 1, 20개 위치, `atol=0`)

</details>

<details>
<summary>④ 갱신과 반복: 코드</summary>

```text
for 미니배치 in 전체 데이터:
  ① model.forward(x_batch)               → logits
  ② criterion.forward(logits, y_batch)   → 손실
  ③ model.backward(criterion.backward()) → model.grads
  ④ optimizer.update(model.params, model.grads)
```

```python
# src/optimizers.py — 가중치 배열을 제자리에서 바꾼다
params[key] -= self.lr * grads[key]
```

`model.params`와 Affine 층은 같은 배열 객체를 공유합니다. 새 배열을 대입하면 Affine 층은 옛 가중치로 계속 계산하므로, 같은 배열을 제자리에서 바꿔야 합니다.

</details>

## 2. 막힌 부분: 손실 함수

팀원 모두가 공부하면서 가장 오래 막힌 부분은 ② 손실 단계였습니다. 막혔던 질문 3개와 그 답, 그리고 우리 코드와 숫자로 확인한 내용을 정리했습니다.

| 막힌 질문 | 답 | 우리 코드에서 확인 |
| --- | --- | --- |
| 목표는 정확도를 높이는 건데, 왜 정확도가 아니라 손실로 학습하나? | 정확도는 파라미터를 조금 바꿔도 변하지 않아 미분이 대부분 0이 된다 | `W2[0,0]`을 바꿔도 정확도는 3.0% 그대로, 손실은 바뀜 |
| 식에는 10개 클래스의 합 Σ가 있는데, 왜 정답 확률 하나만 계산하나? | 정답이 아닌 칸은 t = 0이라 곱하면 0이 된다 | `y_prob[np.arange(B), y_true]` |
| 손실 값 2.30, 0.51은 무엇을 뜻하나? | 정답 확률이 1이면 0, 작아질수록 커진다 | 이론값 2.30 = 정답 확률 0.1, 학습 전 측정값 2.44 |

### 2.1 왜 정확도가 아니라 손실로 학습하나

학습은 "파라미터를 아주 조금 바꿨을 때 지표가 얼마나 변하는가", 즉 미분을 보고 파라미터를 고치는 과정입니다. 그런데 정확도는 맞힌 개수를 세는 값이라, 파라미터를 조금 바꿔서는 맞힌 개수가 바뀌지 않습니다. 그러면 미분이 0이 되어 어느 방향으로 고쳐야 할지 알 수 없습니다.

학습 전 모델에 학습 데이터 100장을 넣고 `W2[0, 0]` 하나만 바꿔 보았습니다. (기준 손실 2.46은 이 100장의 평균입니다.)

| `W2[0, 0]` 변화량 | 손실 | 정확도 |
| --- | --- | --- |
| 0 (기준) | 2.461877 | 3.0% |
| +0.001 | 2.461873 (−0.000005) | 3.0% |
| +0.01 | 2.461831 (−0.000047) | 3.0% |
| +0.1 | 2.461505 (−0.000372) | 3.0% |

정확도는 변하지 않지만 손실은 조금씩 연속으로 변합니다. 그래서 손실의 미분으로 "이 파라미터를 키우면 손실이 줄어든다"는 방향을 알 수 있고, ③ 기울기와 ④ 갱신 단계가 동작할 수 있습니다.

### 2.2 Σ가 있는데 왜 정답 확률 하나만 계산하나

교차 엔트로피 식은 E = −Σ t_k log y_k 입니다. 정답 레이블 t는 정답 칸만 1이고 나머지는 0인 one-hot이므로, 정답이 아닌 9개 항은 0을 곱해 사라집니다. 결국 E = −log(정답 클래스의 확률)만 남습니다.

| 클래스 | 0 | 1 | **2 (정답)** | 3 | … |
| --- | --- | --- | --- | --- | --- |
| y (확률) | 0.1 | 0.05 | **0.6** | 0.0 | … |
| t (one-hot) | 0 | 0 | **1** | 0 | … |
| t × log y | 0 | 0 | **log 0.6** | 0 | … |

그래서 우리 코드는 one-hot을 만들지 않고, 레이블로 정답 확률만 골라냅니다.

```python
# src/losses.py — 행 번호와 정답 레이블로 정답 확률만 고른다
correct_prob = self.y_prob[rows, y_true]          # (B,)
```

### 2.3 손실 값은 무엇을 뜻하나

손실은 −log(정답 확률)입니다. 정답 확률이 1이면 0이고, 0에 가까워질수록 커집니다.

| 정답 확률 | 손실 | 의미 |
| ---: | ---: | --- |
| 1.0 | 0 | 완벽하게 맞힘 |
| 0.6 | 0.51 | 정답을 어느 정도 맞힘 |
| 0.1 | **2.30** | 10개 중 하나를 찍는 상태 |
| 0에 가까움 | 무한대로 커짐 | log(0)을 피하려고 확률의 하한을 1e-7로 자름 (`np.clip`) |

정답 확률 0.1일 때의 손실 2.30(= ln 10)은 10개 클래스를 모두 정확히 1/10로 예측할 때의 이론값입니다. 실제 학습 전 모델은 확률이 정확히 1/10씩은 아니어서, 측정한 손실은 이 근처인 2.44(학습 데이터 128장 평균)였습니다. 미니배치에서는 이 값을 B장에 대해 평균 냅니다. 그래서 데이터 개수와 상관없이 같은 기준으로 비교할 수 있고, ③ 기울기 단계에서도 B로 나눕니다.

## 3. 결과

### 3.1 학습 과정

| 항목 | 값 |
| --- | --- |
| 구조 | 784 → Affine → 128 → ReLU → Affine → 10 |
| 파라미터 수 | 101,770 (`784×128 + 128 + 128×10 + 10`) |
| optimizer / learning rate | SGD / 0.1 |
| epochs / batch size | 10 / 128 |
| 학습 데이터 | MNIST 60,000장 |
| 실행 시간 | 12.7초 (로컬 CPU) |

![MNIST baseline loss](docs/images/mnist_baseline_loss.png)

학습 전 손실은 ln 10(점선) 근처에서 출발하고, 10 epoch 동안 epoch 평균 0.4561에서 0.0903까지 줄었습니다.

### 3.2 모델 성능

학습에 쓰지 않은 test 데이터 10,000장으로 평가했습니다.

| | 학습 전 | 학습 후 |
| --- | ---: | ---: |
| test 정확도 | 9.87% | **97.05%** |

정확도는 실행 상태를 관찰한 값이며 과제의 통과 기준이 아닙니다.

**학습 전후 예측 (test 앞 10장)**

| 샘플 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 정답 | 7 | 2 | 1 | 0 | 4 | 1 | 4 | 9 | 5 | 9 |
| 학습 전 | 3 | 2 | 2 | 3 | 2 | 2 | 2 | 2 | 1 | 0 |
| 학습 후 | 7 | 2 | 1 | 0 | 4 | 1 | 4 | 9 | **6** | 9 |

학습 전에는 대부분 2로 찍었고, 학습 후에는 10장 중 9장을 맞혔습니다.

<details>
<summary>검증 결과 전체</summary>

| 검증 | 실행 조건 | 결과 | 무엇을 확인했는가 |
| --- | --- | --- | --- |
| 전체 테스트 | `pytest tests/` | 36 passed | 값, shape, 불변조건 |
| 초기 손실 | 학습 전 모델, 128개 샘플 | 2.4359 (이론값 ln 10 = 2.3026 근처) | ① 예측, ② 손실 |
| gradient check | 최대 상대 오차 | 2.07e-09 (허용 1e-6) | ③ 기울기 |
| 학습 Smoke | 인공 데이터 1000개, 5 epoch | 아래 표 | ①~④ 연결과 파라미터 변화 |
| MNIST baseline | 위 설정, 10 epoch | 손실 0.4561 → 0.0903 | 실제 데이터 학습 |

| optimizer | epoch 1 | 2 | 3 | 4 | 5 | 학습 데이터 정확도 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SGD lr 0.1 | 1.6378 | 0.5561 | 0.2155 | 0.1160 | 0.0760 | 100.0% |
| Adam lr 0.001 | 1.6504 | 0.4554 | 0.0742 | 0.0171 | 0.0071 | 100.0% |

epoch 1 평균이 ln 10보다 낮은 이유는 epoch 1 안에서도 미니배치마다 이미 갱신이 일어나기 때문입니다.

</details>

<details>
<summary>예상 질문</summary>

1. **logits와 확률은 어떻게 다른가?**
   logits는 범위와 합에 제한이 없는 점수입니다. 소프트맥스를 거치면 각 값이 0~1이 되고 행의 합이 1이 되어 확률로 읽을 수 있습니다.
2. **학습 전 손실이 ln 10 근처인 이유는?**
   학습 전에는 10개 클래스의 확률이 거의 같아 정답 확률이 약 1/10이고, −ln(1/10) = ln 10이기 때문입니다.
3. **gradient check는 무엇과 무엇을 비교하는가?**
   파라미터 하나를 ±h만큼 바꿔 구한 수치 미분과 backward가 구한 기울기를 비교합니다.
4. **기울기의 반대 방향으로 옮기면 왜 손실이 줄어드는가?**
   기울기가 양수면 그 값을 키울 때 손실이 늘어난다는 뜻이므로, 줄이는 쪽으로 옮기면 손실이 줄어듭니다. 음수면 반대입니다.
5. **손실이 줄면 일반화 성능도 보장되는가?**
   아닙니다. 학습 손실은 학습 데이터에서만 잰 값이므로, 학습에 쓰지 않은 test 데이터의 정확도로 따로 확인했습니다.

</details>
