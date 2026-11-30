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
