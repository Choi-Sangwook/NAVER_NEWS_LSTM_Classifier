"""PyCharm에서 바로 실행할 수 있는 BBC 기사 RNN 분류 프로젝트 진입점."""

from app.config import Config
from app.predict import load_artifacts, predict_text
from app.train import train_model


if __name__ == "__main__":
    # 프로젝트 전역 설정 객체를 생성한다.
    config = Config()

    # 샘플 BBC 기사 데이터로 LSTM 분류 모델을 학습하고 모델 파일을 저장한다.
    train_model(config)

    # 저장된 모델과 단어 사전, 라벨 사전을 다시 불러와 실제 서비스 예측 흐름을 확인한다.
    model, metadata = load_artifacts(config)

    # 새롭게 분류할 테스트 기사 문장을 준비한다.
    sample_news = [
        "이상일 '어린이와 청소년이 최신 IT기술을 접하고 과학적 호기심을 탐구하도록 하겠다'",
        "정부, 이공계 학생 위한 장학금 확대…안정적 연구·생활 보장한다",
        "‘지구당 폐지’ 주도 오세훈…정치권 부활 논의에 '제왕적 당대표 강화'",
        "반도체·자동차 주력품목 선전한 수출…경제성장 전망도 '맑음'",
    ]

    for news in sample_news:
        # 테스트 기사 문장을 모델에 입력하여 예측 카테고리를 얻는다.
        predicted_label = predict_text(news, model, metadata, config)

        # 최종 예측 결과를 화면에 출력한다.
        print("\n새 기사:", news)
        print("예측 카테고리:", predicted_label)
