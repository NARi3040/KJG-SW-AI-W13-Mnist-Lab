# 학습 로그

매일 종료 전에 짧게 기록합니다. 동료 코드나 AI의 구현 제안을 보기 전에는 내가 시도한 내용을 먼저 남기세요.

## Day 1 - 2026-11-30

### 오늘 직접 구현한 것

- `Affine.forward` (`src/layers.py`): 입력 저장, `x @ W + b`
- `ReLU.forward` (`src/activations.py`): `x <= 0` mask 저장, 복사본에서 mask 위치를 0으로
- `SoftmaxWithLoss.forward` (`src/losses.py`): 행별 max-shift → exp → 행별 합으로 나누기 → 정답 확률 선택 → clip → `-log` 평균
- `Affine.backward`, `ReLU.backward` 초안 작성 (Day 2에서 검증)
- 결과: `python tools/selfcheck.py --day 1` 13 passed, 커밋 `83a1f75`

### 오늘 확인한 shape와 수식

- 입력/출력 shape:
  - Affine: x `(B, in)` @ W `(in, out)` + b `(out,)` → `(B, out)`. b는 broadcasting으로 모든 행에 더해짐
  - ReLU: 입력과 출력, mask 모두 같은 shape (3차원 `(2, 3, 4)`에서도 유지)
  - Softmax: logits `(B, 10)` → 행별 최댓값 `(B, 1)` → y_prob `(B, 10)` → 정답 확률 `(B,)` → loss 스칼라
  - 전체 흐름(hidden 16): `(2, 784)` → Affine `(2, 16)` → ReLU `(2, 16)` → Affine `(2, 10)`
- 손으로 확인한 계산:
  - ReLU: `[-2, -0.5, 0, 0.5, 2]` → `[0, 0, 0, 0.5, 2]` (0도 막힘)
  - logits `[[1000, 1001, 1002], [0, 1, 2], [0, 0, 0]]`, 정답 `[2, 0, 1]`
    - 1, 2행 확률이 `[0.09, 0.2447, 0.6652]`로 같음 → 행별 최댓값을 빼도 결과가 같음
    - loss = `(-ln 0.6652 - ln 0.09 - ln 0.3333) / 3 ≈ 1.3046`
  - 모든 logits가 0이고 클래스가 10개 → 확률 모두 1/10 → loss = ln 10 ≈ 2.3026
  - 정답 확률이 사실상 0 → clip 하한 1e-7 → loss ≈ 16.12 (무한대가 되지 않음)
- 반드시 성립해야 하는 조건:
  - `y_prob.shape == logits.shape`, `y_prob`의 각 행 합 = 1
  - ReLU와 Softmax는 입력 배열을 수정하지 않음
  - loss는 스칼라

### 막힌 지점과 해결 과정

#### 1. SoftmaxWithLoss: 최댓값과 합을 행마다 구하기

- 증상: 테스트 `probabilities_sum_to_one` 실패. 같은 행 두 개를 넣으면 행 합이 `[0.5, 0.5]`
- 내가 세운 가설: axis 부분에서 잘못된 것이라는 생각이 들었음
- 시도 1: `np.max(logits)`, `np.sum(exp)` → 배열 전체에서 값 하나를 구해서 행 합이 1이 아님. 크기가 다른 행은 확률이 전부 0이 됨
- 시도 2: `logits[0]` → "행마다"가 아니라 0번 행 하나만 꺼내서 y_prob shape가 `(3,)`가 됨
- 시도 3: `logits(axis=1)` → `TypeError: 'numpy.ndarray' object is not callable`. axis는 `np.max`의 인자로 넘겨야 함
- 시도 4: `axis=1`만 추가 → `(B, 10)`과 `(B,)`가 broadcasting되지 않음. 정사각 배열 `(3, 3)`에서는 에러 없이 열 방향으로 빠져서 값이 조용히 틀림
- 해결: `axis=1`, `keepdims=True`를 최댓값과 합 양쪽에 적용 → `(B, 1)`로 각 행에 맞게 적용됨

#### 2. SoftmaxWithLoss: 정답 확률 고르기와 loss

- 증상: `NameError`, `TypeError: only 0-dimensional arrays ...`, `ValueError: The truth value of an array ... is ambiguous`
- 내가 세운 가설: 무언가 변수명을 잘못 넣었다는 생각이 들었음
- 원인과 해결:
  - 변수 이름을 바꾼 뒤 사용하는 곳에 옛 이름(`c`, `exp`)이 남음 → 사용하는 곳까지 함께 바꿈
  - `y_prob`와 `self.y_prob`는 다른 변수 → 저장한 속성 이름으로 읽음
  - `np.arange`에 정답 배열을 넣음 → 행 개수(shape의 첫 번째 축)를 넣음
  - `loss = 정답 확률 - clip한 확률` → 값이 거의 0인 배열이 됨 → clip한 확률에 `-log`를 취하고 평균을 냄

#### 3. ReLU.forward

- 증상: `NameError: name 'outs' is not defined`
- 원인과 해결:
  - return에 쓴 변수 이름 오타 → 위에서 만든 이름으로 수정
  - `self.mask = None` → `None`으로 인덱싱하면 배열 전체가 선택되어 양수까지 0이 됨 → `x <= 0` 비교 결과를 mask로 저장

### 참고 기록

| 출처(교재·동료·AI) | 무엇을 참고했는가 | 내 코드에서 검증한 방법 |
| --- | --- | --- |
| 교재 『밑바닥부터 시작하는 딥러닝』 3.5.1~3.5.3 | softmax 정의, 오버플로 대책(최댓값 빼기) | 큰 logits 행과 작은 logits 행의 확률이 같은지 비교, `numerically_stable_for_large_logits` 테스트 |
| 교재 4.2.2~4.2.4 | 교차 엔트로피, 배치 평균, 레이블로 정답 확률 고르기 | ln 10, 1.3046 손계산과 비교 |

### 코드 없이 답할 질문 3개

1. Affine.forward가 입력 x를 저장해야 하는 이유는 무엇인가?
   - backward는 인자로 dout만 받는다. 그런데 dout를 계산하려면 forward 때의 x가 필요하다. 그래서 forward에서 x를 self.x에 저장해 둔다.
2. logits와 확률은 어떻게 다른가?
   - logits는 모델이 낸 점수라서 범위와 합에 제한이 없다. Softmax를 거치면 각 값이 0에서 1 사이가 되고 행의 합이 1이 되어 확률로 읽을 수 있다.
3. 모든 logits가 같을 때 loss가 ln(10)인 이유는 무엇인가?
   - 모든 logits가 같으면 확률이 모두 1/10 이 된다. 정답 확률도 1/10이므로 loss는 −ln(1/10) = ln 10 ≈ 2.3026이다. 이것은 모델이 무작위로 하나를 찍는 상태의 loss다.

## Day 2 - 2026-11-30

### 오늘 직접 구현한 것

- `SoftmaxWithLoss.backward` (`src/losses.py`): 확률 복사 → 정답 칸에서 1 빼기 → batch_size로 나누기
- `Affine.backward` (`src/layers.py`): `dW = x.T @ dout`, `db = dout의 batch 방향 합`, `dx = dout @ W.T` (Day 1 초안을 검증)
- `ReLU.backward` (`src/activations.py`): dout 복사본에서 forward mask 위치를 0으로 (Day 1 초안을 검증)
- 결과: `python tools/selfcheck.py --day 2` 26 passed, 커밋 `2fddf61`

### 오늘 확인한 shape와 수식

- 입력/출력 shape:
  - Affine: `dW`는 W와 같은 `(in, out)`, `db`는 b와 같은 `(out,)`, `dx`는 x와 같은 `(B, in)`
  - ReLU: `dx`는 `dout`, mask와 같은 shape
  - SoftmaxWithLoss: `dx`는 logits와 같은 `(B, 10)`
- 손으로 확인한 계산:
  - 확률 `[[0.1, 0.2, 0.7], [0.5, 0.3, 0.2]]`, 정답 `[2, 0]`
    - 정답 칸에서 1 빼기 → `[[0.1, 0.2, -0.3], [-0.5, 0.3, 0.2]]`
    - batch_size 2로 나누기 → `[[0.05, 0.1, -0.15], [-0.25, 0.15, 0.1]]`
  - 각 행의 합이 0 → 전체 합도 0. 확률 합 1에서 정답 one-hot 합 1을 빼기 때문
- gradient check:
  - 수치 미분(중심 차분)과 backward로 구한 gradient를 비교, 허용 상대 오차 1e-6
  - `atol=0`, seed 1, 20개 위치로 엄격하게 확인 → 최대 상대 오차 2.07e-09
- 반드시 성립해야 하는 조건:
  - `dW.shape == W.shape`, `db.shape == b.shape`, `dx.shape == x.shape`
  - backward는 forward가 저장한 값(`self.x`, `self.mask`, `self.y_prob`, `self.y_true`)만 사용
  - `self.y_prob` 원본은 수정하지 않음 (복사본에서 계산)

### 막힌 지점과 해결 과정

#### 1. SoftmaxWithLoss.backward: 정답 칸에서만 1 빼기

- 증상: `NameError`, `IndexError`, 행 합이 0이 아닌 gradient
- 내가 세운 가설: 문법적인 부분에서 실수가 발생했을 것으로 추정함.
- 시도 1: `self` 없이 `y_prob`를 씀, 정답 레이블 배열을 확률에서 빼려 함 → `NameError`, 값도 one-hot이 아님
- 시도 2: `prob - 1` → 정답 칸뿐 아니라 모든 칸에서 1을 빼서 행 합이 0이 아니게 됨 (클래스가 C개면 행 합이 1 − C)
- 시도 3: `k = prob[idx] - 1` → 정답 칸만 꺼낸 `(B,)` 배열이 새로 생길 뿐, `(B, 10)` 배열에는 반영되지 않음
- 시도 4: `prob = prob[idx] - 1` → 이름 `prob`를 `(B,)` 새 배열에 다시 붙여서 원래 `(B, 10)` 배열을 잃어버림
- 시도 5: `prob[self.y_prob]` → 확률(실수 배열)로 인덱싱해서 `IndexError`. 인덱스는 행 번호와 정답 레이블이어야 함
- 해결: `prob[idx] = prob[idx] - 1` → 같은 배열의 정답 칸에 결과를 다시 써 넣음
- 배운 점: **읽기 인덱싱**(`a[idx]`는 값을 꺼낸 새 배열)과 **쓰기 인덱싱**(`a[idx] = ...`는 원래 배열의 칸을 바꿈)이 다름. 이름을 다시 붙이는 것과 그 자리에서 바꾸는 것도 다름

### 참고 기록

| 출처(교재·동료·AI) | 무엇을 참고했는가 | 내 코드에서 검증한 방법 |
| --- | --- | --- |
| 교재 5.5.1 | ReLU 역전파: forward에서 막힌 위치는 gradient도 0 | `ReLU` backward 테스트 |
| 교재 5.6.1~5.6.3 | Affine 역전파 식, Softmax-with-Loss 역전파 `(y - t) / B` | 손계산 예시와 비교, shape 테스트 |
| 교재 5.7.3, 부록 A | gradient check 방법, Softmax-with-Loss 미분 유도 | `gradient_check` 최대 상대 오차 2.07e-09 |

### 코드 없이 답할 질문 3개

1. dW, db, dx의 shape는 각각 무엇과 같아야 하는가?
   - dW는 W, db는 b, dx는 forward 입력 x와 같은 shape여야 한다. gradient는 "그 값을 조금 바꾸면 loss가 얼마나 바뀌는가"이므로 값 하나마다 gradient가 하나씩 있어야 하기 때문이다. 예를 들어 x `(B, 784)`, W `(784, 128)`, b `(128,)`이면 dW `(784, 128)`, db `(128,)`, dx `(B, 784)`이다. b는 batch의 모든 행에 똑같이 더해졌으므로 db는 dout을 batch 방향으로 합쳐서 `(128,)`로 만든다.
2. ReLU backward에서 gradient가 0이 되는 위치는 어디인가?
   - forward 때 입력이 0 이하(`x <= 0`)였던 위치다. 그 위치의 출력은 입력과 상관없이 0으로 고정되어 있었으므로, 입력을 조금 바꿔도 출력이 변하지 않는다(기울기 0). 그래서 forward에서 저장한 mask를 그대로 써서 그 위치의 gradient를 막는다. 입력이 양수였던 위치는 출력 = 입력(기울기 1)이라 dout이 그대로 흐른다.
3. gradient check는 어떤 두 gradient를 비교하는가?
   - 수치 미분으로 구한 gradient와 backward(역전파)로 구한 gradient를 비교한다. 수치 미분은 파라미터 하나를 +h, −h만큼 바꿔 loss 차이를 2h로 나누는 방식(중심 차분)이라 느리지만 정의대로 계산해서 믿을 수 있다. 두 값의 상대 오차가 1e-6보다 작으면 backward 식이 맞다고 판단한다.

## Day 3 - 2026-11-30

### 오늘 직접 구현한 것

- `SGD.update` (`src/optimizers.py`): params의 모든 key에 대해 `-=`로 제자리 갱신
- `train()` (`src/training.py`): `raise` 줄 삭제, TODO 1~4 연결
  - Forward(`train=True`) → Loss(`criterion.forward`) → Backward(`criterion.backward()` 결과를 `model.backward`에) → Update(`optimizer.update(model.params, model.grads)`)
- 결과: `python tools/selfcheck.py --day 3` 10 passed, `pytest tests/` 전체 36 passed

### 오늘 확인한 shape와 수식

- 갱신 식: `param ← param − lr × grad` (gradient의 반대 방향으로 이동)
- 한 미니배치 흐름: x_batch `(128, 784)` → logits `(128, 10)` → loss 스칼라 → `model.grads` (params와 같은 key, 같은 shape) → params 갱신
- smoke 테스트용 인공 데이터(1000개, 5 epoch, batch 128)로 확인한 epoch별 평균 loss:

  | optimizer | epoch 1 | 2 | 3 | 4 | 5 | 학습 데이터 정확도 |
  | --- | --- | --- | --- | --- | --- | --- |
  | SGD lr 0.1 | 1.6378 | 0.5561 | 0.2155 | 0.1160 | 0.0760 | 100.0% |
  | Adam lr 0.001 | 1.6504 | 0.4554 | 0.0742 | 0.0171 | 0.0071 | 100.0% |

  - `lr=0`(갱신 없음)으로 1 epoch 돌리면 loss 2.3819 → 학습 전 loss는 ln 10 ≈ 2.3026 근처 (`first_loss_is_near_log_num_classes` 통과)
  - 표의 epoch 1 값이 2.3보다 낮은 이유: epoch 1 안에서도 미니배치마다 이미 갱신이 일어나서 뒤쪽 배치의 loss가 낮음
- 반드시 성립해야 하는 조건:
  - 학습 후에도 `model.params["W1"]`은 학습 전과 **같은 배열 객체** (제자리 갱신 확인: `is` 비교 True)
  - optimizer가 SGD든 Adam이든 `update(params, grads)` 호출 모양은 같음

### 막힌 지점과 해결 과정

#### 1. train(): Update 단계 누락

- 증상: 6 passed, 4 failed. `loss_decreases_with_adam`, `loss_decreases_with_sgd`, `parameters_actually_change`, `model_can_fit_training_data` 실패. 인공 데이터 정확도 14.8%
- 내가 세운 가설: 코드가 미완성일 것으로 추정함
- 원인: TODO 4 자리를 비워 둠 → gradient는 계산하지만 파라미터에 반영하지 않아서 학습 전 상태(무작위로 찍는 수준, 약 10%) 그대로
- 해결: `optimizer.update(model.params, model.grads)` 추가 → 10 passed

#### 2. SGD.update: 제자리 갱신 (막히지 않았지만 Day 2와 연결된 개념)

- `params[key] = params[key] - lr * grads[key]`는 dict 칸에 새 배열을 넣음 → Affine 레이어는 옛 배열을 계속 봐서 학습이 안 됨
- `params[key] -= lr * grads[key]`는 같은 배열의 내용을 바꿈 → params dict와 Affine 레이어가 함께 바뀜
- Day 2의 "이름 다시 붙이기 vs 그 자리에서 바꾸기"와 같은 개념이라 처음부터 `-=`로 작성

### 참고 기록

| 출처(교재·동료·AI) | 무엇을 참고했는가 | 내 코드에서 검증한 방법 |
| --- | --- | --- |
| 교재 4.4.1, 6.1.2 | 경사 하강법, SGD 갱신 식 | `test_sgd.py` 4 passed (`update_is_in_place` 포함) |
| 교재 4.5 | 미니배치 학습 루프 구성 | `test_training_smoke.py` 6 passed, loss 감소 표 |

### 코드 없이 답할 질문 3개

1. SGD가 파라미터 배열을 제자리에서 갱신해야 하는 이유는 무엇인가?
   - TwoLayerNet의 params dict와 Affine 레이어가 같은 W, b 배열 객체를 공유하기 때문이다. `params[key] = params[key] - ...`처럼 새 배열을 만들어 넣으면 dict만 새 배열을 보고, Affine 레이어는 옛 배열을 계속 본다. 그러면 forward 결과가 바뀌지 않아 학습이 되지 않는다. `-=`로 원래 배열의 내용을 바꾸면 두 곳이 함께 바뀐다.
2. Forward, Loss, Backward, Update가 이 순서인 이유는 무엇인가?
   - 각 단계가 앞 단계의 결과를 쓰기 때문이다. Loss는 Forward가 낸 logits가 있어야 계산할 수 있다. Backward는 Forward와 Loss가 저장해 둔 값(x, mask, 확률, 정답)이 있어야 gradient를 만들 수 있다. Update는 Backward가 채운 grads가 있어야 파라미터를 바꿀 수 있다. 갱신된 파라미터는 다음 미니배치의 Forward에서 쓰이고, 이 반복으로 loss가 줄어든다.
3. loss 감소가 일반화 성능까지 보장하지 않는 이유는 무엇인가?
   - 학습 loss는 학습에 쓴 데이터에서만 잰 값이기 때문이다. 모델이 학습 데이터의 패턴뿐 아니라 그 데이터에만 있는 잡음까지 외우면 학습 loss는 계속 줄어도 처음 보는 데이터에서는 틀릴 수 있다(과적합). 그래서 일반화 성능은 학습에 쓰지 않은 test 데이터로 정확도를 따로 재서 확인해야 한다.
