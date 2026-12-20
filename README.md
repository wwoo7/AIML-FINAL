# 야구 동작 분류 (투구 / 스윙 / 번트)

MediaPipe 포즈 키포인트(33개 관절)로 야구 영상의 동작을 투구(pitch), 스윙(swing), 번트(bunt) 중 하나로 분류합니다.

## 환경
- Python 3.11 (3.10~3.12 확인 권장, MediaPipe 지원 버전)
- 설치

```
pip install -r requirements.txt
```

## 폴더
- `code/extract.py` 영상 → 키포인트(.npy)
- `code/train.py` 베이스라인 + 실험 1~3, LOOCV(5 seeds), 혼동 행렬
- `code/test_eval.py` 12개 학습 영상으로 학습 → 테스트 영상 6개 평가, 모델 저장
- `code/demo.py` 데모 영상 생성(스켈레톤, 예측 라벨, 확신도, 정답/오답)
- `keypoints/train`, `keypoints/test` 키포인트, `keypoints/labels.csv` 라벨 (파일 이름 앞부분이 라벨)
- `models/baseline.pkl`, `models/final.pkl` 학습된 모델(5개 seed 묶음), `models/pose_landmarker_full.task` MediaPipe 모델
- `results/` 혼동 행렬 이미지, 결과 JSON

원본·데모 영상은 레포에 넣지 않았습니다. 키포인트만으로 아래 2~3단계를 재현할 수 있습니다.

## 재실행 순서
1. (영상이 있을 때만) 키포인트 추출
```
python code/extract.py videos/train keypoints/train
python code/extract.py videos/test keypoints/test
```
2. 학습과 실험(LOOCV)
```
python code/train.py keypoints/train results
```
3. 테스트 평가와 모델 저장
```
python code/test_eval.py keypoints/train keypoints/test results models
```
4. 데모 영상(테스트 영상 필요)
```
python code/demo.py videos/test keypoints/test results/test_results.json demo.mp4
```

## 결과 요약
학습 영상 12개(클래스당 4개), LOOCV 5 seeds 평균 정확도

| 설정 | 정확도 |
|---|---|
| 베이스라인 (원래 좌표) | 51.7% |
| 실험 1: + 엉덩이 중심·몸통 길이 정규화 | 75.0% |
| 실험 2: + 관절 속도 | 61.7% |
| 실험 3: + 좌우 반전 증강 (최종) | 80.0% |

직접 촬영한 테스트 영상 6개(클래스당 2개, 학습·검증에 사용하지 않음)

| 모델 | 테스트 정확도 |
|---|---|
| 베이스라인 | 50.0% (3/6) |
| 최종 모델 | 33.3% (2/6) |

최종 모델은 처음 보는 촬영 환경에서 대부분을 번트로 예측했습니다. 자세한 분석은 보고서에 있습니다.

참고: 코드의 실험 3 설정(`CFGS`)은 정규화, 속도 특징, 좌우 반전이 모두 켜진 상태이며 80.0%는 이 설정의 결과입니다. 분류기는 scikit-learn MLP(은닉층 128, alpha 1e-3, max_iter 500)입니다.
