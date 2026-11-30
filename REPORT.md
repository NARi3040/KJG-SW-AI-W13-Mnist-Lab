# REPORT - NumPy 신경망으로 손글씨 숫자 인식

코드를 길게 복사하지 말고, 구현할 때 판단한 내용과 검증 근거를 작성하세요.

## 0. 팀 정보

| 반 | 팀명 | 팀원 | 구현·리뷰 방식 |
| --- | --- | --- | --- |
| 303 | 2팀 | 노도현 | GITHUB 활용 |
| 303 | 2팀 | 박준호 | GITHUB 활용 |
| 303 | 2팀 | 임동호 | GITHUB 활용 |

## 1. 전체 학습 흐름

MNIST baseline에서 실제로 실행한 batch의 shape입니다. batch 크기 B와 hidden 크기 H가 둘 다 128이라, 어느 축인지 알 수 있게 문자와 숫자를 함께 적었습니다.

```text
x_batch                       (B, 784) = (128, 784)
-> Affine 1                   (B, H) = (128, 128)
-> ReLU                       (B, H) = (128, 128)
-> Affine 2 / logits          (B, 10) = (128, 10)
-> SoftmaxWithLoss            scalar

loss
-> dlogits                    (B, 10) = (128, 10)
-> Affine 2 backward          dW2 (H, 10) = (128, 10) / db2 (10,) / dx (B, H) = (128, 128)
-> ReLU backward              (B, H) = (128, 128)
-> Affine 1 backward          dW1 (784, H) = (784, 128) / db1 (H,) = (128,) / dx (B, 784) = (128, 784)
-> optimizer update           W1, b1, W2, b2를 제자리에서 갱신
```

`Forward -> Loss -> Backward -> Update`가 이 순서여야 하는 이유는 각 단계가 앞 단계의 결과를 쓰기 때문입니다.

- Loss는 Forward가 낸 logits가 있어야 계산할 수 있습니다.
- Backward는 Forward와 Loss가 저장해 둔 값(`x`, `mask`, `y_prob`, `y_true`)이 있어야 gradient를 만들 수 있습니다.
- Update는 Backward가 채운 `grads`가 있어야 파라미터를 바꿀 수 있습니다.
- 갱신된 파라미터는 다음 미니배치의 Forward에서 쓰이고, 이 반복으로 loss가 줄어듭니다.

## 2. 핵심 구현

### 2.1 Affine

- `x @ W + b`에서 각 배열의 shape: x `(B, 784)` @ W `(784, 128)` → `(B, 128)`, 여기에 b `(128,)`가 broadcasting으로 모든 행에 더해집니다.
- `dW = x.T @ dout`이 되는 이유: `W[i, j]`는 모든 샘플 n의 출력 `out[n, j]`에 `x[n, i]`만큼 영향을 줍니다. 그래서 `dW[i, j] = Σ_n x[n, i] · dout[n, j]`이고, 이것을 행렬로 쓰면 `xᵀ · dout`입니다. shape도 `(784, B) @ (B, 128) = (784, 128)`로 W와 같습니다.
- `db`를 batch 방향으로 합산하는 이유: 같은 b가 batch의 모든 행에 더해졌으므로, b를 조금 바꾸면 모든 샘플의 출력이 함께 바뀝니다. 그래서 샘플별 gradient를 batch 방향으로 더해 `(128,)`로 만듭니다.
- forward 입력을 저장해야 하는 이유: backward는 `dout`만 인자로 받는데, `dW`를 계산하려면 forward 때의 `x`가 필요합니다.

### 2.2 ReLU

- forward에서 저장한 mask: 입력이 0 이하인 위치(`x <= 0`)입니다. 입력과 같은 shape의 bool 배열입니다.
- backward에서 gradient가 0이 되는 위치와 이유: forward 때 입력이 0 이하였던 위치입니다. 그 위치의 출력은 입력과 상관없이 0으로 고정되어 있어서, 입력을 조금 바꿔도 출력이 변하지 않습니다(기울기 0). 입력이 양수였던 위치는 출력 = 입력(기울기 1)이라 `dout`이 그대로 흐릅니다.

### 2.3 SoftmaxWithLoss

- logits와 확률의 차이: logits는 마지막 Affine이 낸 점수라서 범위와 합에 제한이 없습니다. Softmax를 거치면 각 값이 0~1이 되고 행의 합이 1이 되어 확률로 읽을 수 있습니다.
- max-shift를 적용한 이유: logits가 크면 `exp`가 overflow됩니다. 분자와 분모에 같은 상수 `e^(−c)`를 곱해도 결과가 같으므로, 행마다 최댓값을 빼서 지수의 입력을 0 이하로 만듭니다. logits `[1000, 1001, 1002]`와 `[0, 1, 2]`의 확률이 모두 `[0.09, 0.2447, 0.6652]`로 같은 것을 확인했습니다.
- 모든 logits가 같을 때 loss가 `ln(10)`인 이유: 10개 클래스의 확률이 모두 1/10이 되므로 정답 확률도 1/10이고, loss = −ln(1/10) = ln 10 ≈ 2.3026입니다. 10개 중 하나를 무작위로 찍는 상태의 loss입니다.
- gradient가 `(확률 - 정답 one-hot) / batch_size`가 되는 의미: 정답 칸은 확률 − 1로 음수가 되어 "이 점수를 올리면 loss가 줄어든다"는 뜻이고, 오답 칸은 확률 그대로 양수가 되어 "이 점수를 내리면 loss가 줄어든다"는 뜻입니다. forward에서 batch 평균을 냈으므로 backward에서도 batch_size로 나눕니다. 각 행의 합은 확률 합 1에서 one-hot 합 1을 빼므로 0입니다.

### 2.4 SGD와 학습 루프

- gradient 반대 방향으로 이동하는 이유: gradient는 파라미터를 조금 키울 때 loss가 늘어나는 방향과 크기입니다. 그래서 반대 방향으로 옮기면(`param ← param − lr × grad`) loss가 줄어듭니다.
- 파라미터를 제자리에서 갱신해야 하는 이유: `TwoLayerNet`의 `params` dict와 Affine 층이 같은 W, b 배열 객체를 공유합니다. 새 배열을 만들어 dict에 넣으면 Affine 층은 옛 배열을 계속 보게 되어 forward 결과가 바뀌지 않습니다. `-=`로 원래 배열의 내용을 바꾸면 두 곳이 함께 바뀝니다.
- 한 미니배치에서 실행한 네 단계:
  1. Forward: `model.forward(x_batch, train=True)`로 logits `(128, 10)`
  2. Loss: `criterion.forward(logits, y_batch)`로 스칼라 loss
  3. Backward: `criterion.backward()`의 결과를 `model.backward()`에 넘겨 `model.grads`를 채움
  4. Update: `optimizer.update(model.params, model.grads)`

## 3. 검증 결과

| 검증 | 실행 조건 | 결과 | 무엇을 확인했는가 |
| --- | --- | --- | --- |
| 작은 배열 단위 테스트 | 각 함수 (`python tools/selfcheck.py --day 1`, `--day 2`, `--day 3`) | day 1: 13, day 2: 26 (day 1 forward 테스트 13개 포함), day 3: 10 passed | 값과 shape |
| 초기 loss | `ln(10)` = 2.3026과 비교 | MNIST 학습 데이터 앞 128장, 학습 전 모델: 2.4359 / 인공 데이터 1000개, `lr=0`으로 1 epoch 평균: 2.3819 | 출력층 forward |
| gradient check | 최대 상대 오차, 허용 1e-6 | LEARNING_LOG 기록 2.07e-09 (seed 1, 20개 위치, `atol=0`, 모델·입력은 기록하지 않음) / 설정을 명시한 재실행 3.19e-08 | backward 수학적 일치 |
| 학습 Smoke | 인공 데이터 1000개, 5 epoch, SGD lr 0.1 | 1.6378 -> 0.0760, 학습 데이터 정확도 100% | 네 단계 연결과 parameter 변화 |
| 전체 테스트 | `pytest tests/ -v`, `python tools/selfcheck.py --all` | 36 passed (day 2의 26개 + day 3의 10개) | 전체 불변조건 |

인공 데이터 정확도 검사는 학습 연결을 확인하는 테스트일 뿐 MNIST 성능 목표가 아닙니다.

- **초기 loss와 첫 epoch loss의 차이:** 4절의 첫 epoch loss 0.4561은 학습 전 값(2.4359)보다 훨씬 낮습니다. epoch 1 평균은 469개 미니배치를 갱신하면서 나온 loss의 평균이라, 학습 전 값에 가까운 것은 앞쪽 몇 개 배치뿐이기 때문입니다.
- **gradient check 재실행 설정:** `TwoLayerNet(hidden_size=16, seed=0)`, MNIST 학습 데이터 앞 8장, `gradient_check(model, SoftmaxWithLoss(), x, y, num_checks=20, seed=1, atol=0)`. LEARNING_LOG의 2.07e-09는 당시 모델과 입력을 기록하지 않아 같은 값을 재현하지 못했습니다. 두 값 모두 허용 기준 1e-6보다 충분히 작습니다.

## 4. MNIST 실행 관찰

| 항목 | 값 |
| --- | --- |
| hidden size | 128 |
| optimizer / learning rate | SGD / 0.1 |
| epochs / batch size | 10 / 128 |
| 파라미터 수 | 101,770 |
| 첫 epoch loss | 0.4561 |
| 마지막 epoch loss | 0.0903 |
| 관찰한 정확도 | test 10,000장 97.05% (학습 전 9.87%) |
| 실행 시간 | 12.7초 (로컬 Windows PC, CPU). 환경에 따라 다르며, 리뷰어 환경에서는 36.5초 |

학습 전 모델은 test 앞 10장 중 6장을 2로 예측하는 등 대부분을 비슷한 숫자로 찍어서 1장만 맞혔습니다. 학습 후에는 10장 중 9장을 맞혔고, 틀린 1장은 정답 5를 6으로 예측했습니다.

정확도는 실행 상태를 관찰하기 위한 값이며 제출 통과 기준이 아닙니다.

손실 그래프: [docs/images/mnist_baseline_loss.png](docs/images/mnist_baseline_loss.png)

## 5. 오류와 해결 과정

| 증상 | 처음 세운 가설 | 확인한 최소 입력 | 실제 원인 | 수정 후 검증 |
| --- | --- | --- | --- | --- |
| Softmax 행 합이 1이 아님 (`probabilities_sum_to_one` 실패) | axis 부분이 잘못됨 | 같은 행 두 개 → 행 합 `[0.5, 0.5]`, 정사각 `(3, 3)` logits | `np.max`, `np.sum`에 axis가 없어 배열 전체에서 값 하나를 구함. `axis=1`만 쓰면 `(B,)`가 되어 broadcasting이 어긋남 | `axis=1, keepdims=True`로 `(B, 1)`을 만든 뒤 행 합 1, 큰 logits 테스트 통과 |
| Softmax backward에서 `NameError`, `IndexError`, 행 합이 0이 아닌 gradient | 문법 실수 | (기록하지 않음) | `prob = prob[idx] - 1`이 정답 칸만 담은 `(B,)` 새 배열에 이름을 다시 붙여 `(B, 10)` 배열을 잃어버림 | `prob[idx] = prob[idx] - 1`로 같은 배열에 써 넣고, 손계산 `[[0.05, 0.1, -0.15], [-0.25, 0.15, 0.1]]`과 일치 |
| `train()` 실행 후 loss가 줄지 않음 (4 failed, 인공 데이터 정확도 14.8%) | 코드가 미완성 | Synthetic Smoke 데이터 | TODO 4(Update)를 비워 둬서 gradient를 파라미터에 반영하지 않음 | `optimizer.update` 추가 후 `python tools/selfcheck.py --day 3` 10 passed |
| ReLU forward에서 `NameError: name 'outs' is not defined`, 이후 양수까지 0이 됨 | (기록하지 않음) | `[-2, -0.5, 0, 0.5, 2]` | return의 변수 이름 오타, 그리고 `self.mask = None`으로 인덱싱해서 배열 전체가 선택됨 | `self.mask = (x <= 0)`으로 바꾼 뒤 `[0, 0, 0, 0.5, 2]` 확인 |

## 6. 참고와 AI 사용 기록

| 출처 | 질문·참고 내용 | 내가 먼저 시도한 것 | 직접 검증한 방법 |
| --- | --- | --- | --- |
| 교재 3.5.1~3.5.3 | softmax 정의, 오버플로 대책(최댓값 빼기) | 축 없이 `np.max`를 쓴 1차원 버전 | 큰 logits 행과 작은 logits 행의 확률 비교, `numerically_stable_for_large_logits` 테스트 |
| 교재 4.2.2~4.2.4 | 교차 엔트로피, 배치 평균, 레이블로 정답 확률 고르기 | `loss = 정답 확률 − clip(정답 확률)`로 계산해서 값이 거의 0인 배열이 나옴 | 모든 logits가 0일 때 ln 10 ≈ 2.3026, logits `[[1000, 1001, 1002], [0, 1, 2], [0, 0, 0]]`·정답 `[2, 0, 1]`일 때 `(−ln 0.6652 − ln 0.09 − ln 0.3333) / 3 ≈ 1.3046` 손계산과 비교 |
| 교재 4.2.5 | 정확도 대신 loss를 지표로 쓰는 이유 | - | 학습 전 모델에서 `W2[0, 0]`을 0.001~0.1 바꿔도 정확도는 3.0% 그대로, loss는 2.461877 → 2.461505로 변하는 것 확인 |
| 교재 5.5.1, 5.6.1~5.6.3 | ReLU·Affine·Softmax-with-Loss 역전파 식 | Day 1에 backward 초안 작성 | 손계산 예시와 비교, shape 테스트 |
| 교재 5.7.3, 부록 A | gradient check 방법, Softmax-with-Loss 미분 유도 | - | gradient check 최대 상대 오차: LEARNING_LOG 기록 2.07e-09, 설정을 명시한 재실행 3.19e-08 (3절) |
| 교재 4.4.1, 4.5, 6.1.2 | 경사 하강법, SGD 갱신 식, 미니배치 학습 루프 | 처음부터 `-=`로 작성 | `test_sgd.py`, `test_training_smoke.py` 통과 |
| AI (Claude Code) | MNIST baseline 실행과 정확도·실행 시간 측정, 정확도와 loss 비교 실험 스크립트 작성 | - | 손실 값이 그래프와 일치하는지, 파라미터 수가 `784×128 + 128 + 128×10 + 10`과 같은지 확인 |
| AI (Claude Code) | 발표 자료(README) 구성과 문장 작성, 신경망 학습 전체 흐름 설명 | 발표 구성(흐름 → 막힌 부분 → 결과)을 정하고, 팀원과 이야기해 막힌 주제(손실 함수)를 정함 | 발표 자료의 수치를 `LEARNING_LOG.md` 기록과 재실행 결과로 대조 (재실행은 AI가 수행) |
| AI 리뷰 봇 (Claude, Giga-DeepSeek) | PR 리뷰 | - | 지적 사항을 확인하고 반영할 항목을 선택 |

## 7. 회고

- 이제 코드와 shape으로 설명할 수 있는 개념: Affine forward/backward의 shape 규칙(`dW`, `db`, `dx`가 각각 W, b, x와 같은 shape), ReLU mask가 forward와 backward에서 같은 위치를 막는 이유, Softmax-with-Loss gradient가 `(확률 − 정답) / B`이고 행 합이 0인 이유, 제자리 갱신이 필요한 이유
- 다시 구현한다면 먼저 확인할 것: 배치 연산에서 `axis`와 `keepdims`로 결과 shape이 맞는지, 읽기 인덱싱(`a[idx]`)과 쓰기 인덱싱(`a[idx] = ...`)을 구분했는지, 학습 루프의 네 단계가 모두 연결됐는지
