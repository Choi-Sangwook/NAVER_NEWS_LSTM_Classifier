# NAVER 뉴스 LSTM 기사 분류기

네이버 뉴스 섹션별 기사 제목을 크롤링해, **LSTM으로 6개 카테고리(정치·경제·사회·생활/문화·세계·IT/과학)를 자동 분류**하는 프로젝트입니다. 기존 BBC 영문 기사 분류 실습을 한국어 네이버 뉴스 기반으로 전환하고, 데이터 확장·전처리·모델 구조·학습 전략을 단계적으로 고도화했습니다.

## 주요 구현 내용
1. **데이터 수집** — 네이버 뉴스 "기사 더보기" API를 커서 방식으로 따라가며 섹션별 기사 제목을 수집하고, `data/naver_news.csv`로 캐싱합니다(파일이 있으면 재사용, 없으면 크롤링).
2. **한국어 전처리** — KoNLPy `Okt`로 형태소 분석(`stem=True`)해 명사·동사·형용사·영문만 남기고, 숫자는 `<NUM>`으로 일반화하며 불용어를 제거합니다.
3. **토큰화·패딩·라벨 인코딩** — 단어 사전 생성, 정수 시퀀스 변환, 동일 길이 패딩, 카테고리 정수 인코딩.
4. **모델** — Embedding + **양방향(Bidirectional) LSTM** + 평균/최대 풀링 + Dropout + Linear.
5. **학습** — AdamW 옵티마이저 + weight decay, **조기 종료(early stopping)** 로 과적합을 방지하고 최고 검증 정확도 시점의 가중치를 복원합니다.
6. **평가·시각화** — 정확도, macro precision/recall/F1, 학습 곡선, 혼동 행렬을 `outputs/`에 저장합니다.

## 프로젝트 구조
```
NAVER_NEWS_LSTM_Classifier/
├─ app/
│  ├─ __init__.py
│  ├─ config.py        # 하이퍼파라미터 설정 (dataclass)
│  ├─ data.py          # 네이버 뉴스 크롤링 + CSV 캐싱
│  ├─ preprocess.py    # Okt 형태소 분석 기반 한국어 전처리
│  ├─ model.py         # 양방향 LSTM + 풀링 분류 모델
│  ├─ train.py         # 학습 · 평가 · 조기 종료 · 결과 저장
│  ├─ predict.py       # 저장된 모델로 새 기사 분류
│  └─ visualize.py     # 학습 곡선 · 혼동 행렬 시각화
├─ data/               # naver_news.csv (크롤링 결과 캐시, git 미포함)
├─ models/             # 학습된 모델 가중치 (git 미포함)
├─ outputs/            # 학습 곡선 · 혼동 행렬 · 평가 리포트
├─ main.py             # 학습 → 저장 → 새 기사 예측 진입점
├─ requirements.txt
├─ .gitignore
└─ README.md
```

## 실행 방법
```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
python main.py
```
> ⚠️ 한국어 형태소 분석기 `KoNLPy(Okt)`는 **Java(JDK 8 이상)** 가 설치되어 있어야 동작합니다.

## 하이퍼파라미터 변경에 따른 성능 변화
프로젝트를 고도화하며 단계별로 측정한 평가(검증) 정확도입니다.

| 단계 | 변경 내용 | 데이터 수 | 정확도 |
|:---:|---|:---:|:---:|
| 1 | 초기 상태 (단방향 LSTM, epochs=8, max_len=80, dim=64, batch=8) | 271 | 0.235 |
| 2 | **데이터 확장** (더보기 크롤링 12페이지) | 2,575 | 0.638 |
| 3 | **모델·하이퍼파라미터 튜닝** (양방향 LSTM+풀링, dim=128, max_len=25, batch=32, epochs=30, weight_decay) | 2,575 | 0.662 |
| 4 | **데이터 추가 확장** (더보기 24페이지) | 5,152 | 0.680 |
| 5 | **옵티마이저 변경** (Adam → AdamW) | 5,152 | 0.686 |
| 6 | **조기 종료(early stopping) 적용** | 5,152 | 0.676 |

- 가장 큰 개선은 **데이터 확장**이었습니다(0.235 → 0.638). 초기 271건은 데이터가 너무 적어 과적합을 피할 수 없었습니다.
- 6단계의 정확도(0.676)는 5단계(0.686)와 비슷하지만, 과적합된 막판 가중치 대신 **일반화가 가장 잘 된 시점**의 가중치를 사용합니다(검증 손실 2.1 → 1.27). 새 기사에 대한 안정성이 더 높습니다.

## 최종 평가 결과 (output)

### 평가 지표
```
평가 정확도: 0.6762
macro precision: 0.6847 | macro recall: 0.6765 | macro F1: 0.6778

              precision    recall  f1-score   support

       IT/과학       0.57      0.62      0.59       215
          경제       0.63      0.54      0.58       216
          사회       0.69      0.68      0.69       215
       생활/문화       0.59      0.74      0.66       215
          세계       0.82      0.71      0.76       213
          정치       0.81      0.77      0.79       214

    accuracy                           0.68      1288
   macro avg       0.68      0.68      0.68      1288
weighted avg       0.68      0.68      0.68      1288
```

### 학습 곡선
![학습 곡선](outputs/learning_curve.png)

학습 손실은 빠르게 0으로 수렴하지만 검증 손실은 초반 이후 상승해, 조기 종료로 검증 정확도가 가장 높은 시점의 모델을 채택합니다.

### 혼동 행렬
![혼동 행렬](outputs/confusion_matrix.png)

정치·세계·사회는 비교적 잘 구분되며, **IT/과학 ↔ 경제**가 가장 많이 혼동됩니다(예: "삼성전자 반도체 실적", "네이버 주가"처럼 어휘가 겹치는 기사).
