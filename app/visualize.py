"""학습 곡선과 혼동 행렬을 그려 파일로 저장하는 시각화 모듈."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence

import matplotlib

matplotlib.use("Agg")  # 창을 띄우지 않고 이미지 파일로만 저장하기 위한 백엔드를 사용한다.
import matplotlib.pyplot as plt
from matplotlib import font_manager
from sklearn.metrics import confusion_matrix


def _set_korean_font() -> None:
    """그래프에서 한글 라벨이 깨지지 않도록 한글 폰트를 설정한다."""

    for name in ("Malgun Gothic", "AppleGothic", "NanumGothic"):  # 운영체제별 대표 한글 폰트를 순서대로 시도한다.
        if any(f.name == name for f in font_manager.fontManager.ttflist):  # 설치되어 있는 폰트인지 확인한다.
            plt.rcParams["font.family"] = name                    # 사용 가능한 첫 한글 폰트를 적용한다.
            break
    plt.rcParams["axes.unicode_minus"] = False                    # 마이너스 기호가 깨지는 현상을 막는다.


def plot_learning_curve(history: Dict[str, List[float]], save_path: Path) -> None:
    """epoch별 손실과 정확도 변화를 두 개의 그래프로 그려 저장한다."""

    _set_korean_font()                                            # 한글 폰트를 먼저 설정한다.
    epochs = range(1, len(history["train_loss"]) + 1)             # x축으로 사용할 epoch 번호를 만든다.
    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(12, 5))  # 손실과 정확도를 나란히 그릴 두 개의 축을 만든다.

    ax_loss.plot(epochs, history["train_loss"], marker="o", label="학습 손실")  # 학습 손실 곡선을 그린다.
    ax_loss.plot(epochs, history["val_loss"], marker="o", label="검증 손실")    # 검증 손실 곡선을 그린다.
    ax_loss.set_title("손실 곡선"); ax_loss.set_xlabel("epoch"); ax_loss.set_ylabel("loss"); ax_loss.legend()

    ax_acc.plot(epochs, history["train_acc"], marker="o", label="학습 정확도")  # 학습 정확도 곡선을 그린다.
    ax_acc.plot(epochs, history["val_acc"], marker="o", label="검증 정확도")    # 검증 정확도 곡선을 그린다.
    ax_acc.set_title("정확도 곡선"); ax_acc.set_xlabel("epoch"); ax_acc.set_ylabel("accuracy"); ax_acc.legend()

    fig.tight_layout()                                            # 그래프 요소가 겹치지 않게 여백을 정리한다.
    save_path.parent.mkdir(parents=True, exist_ok=True)           # 저장 폴더가 없으면 만든다.
    fig.savefig(save_path, dpi=120)                               # 그래프를 이미지 파일로 저장한다.
    plt.close(fig)                                                # 메모리 누수를 막기 위해 figure를 닫는다.


def plot_confusion_matrix(y_true: Sequence[int], y_pred: Sequence[int],
                          class_names: Sequence[str], save_path: Path) -> None:
    """실제 라벨과 예측 라벨로 혼동 행렬을 그려 저장한다."""

    _set_korean_font()                                            # 한글 폰트를 먼저 설정한다.
    cm = confusion_matrix(y_true, y_pred)                         # 실제값과 예측값으로 혼동 행렬을 계산한다.
    fig, ax = plt.subplots(figsize=(7, 6))                        # 혼동 행렬을 그릴 축을 만든다.
    image = ax.imshow(cm, cmap="Blues")                           # 행렬을 색 농도로 표현한다.

    ax.set_xticks(range(len(class_names)))                        # x축 눈금을 클래스 수만큼 둔다.
    ax.set_xticklabels(class_names, rotation=45, ha="right")      # 예측 카테고리명을 x축에 표시한다.
    ax.set_yticks(range(len(class_names)))                        # y축 눈금을 클래스 수만큼 둔다.
    ax.set_yticklabels(class_names)                               # 실제 카테고리명을 y축에 표시한다.
    ax.set_xlabel("예측"); ax.set_ylabel("실제"); ax.set_title("혼동 행렬")

    threshold = cm.max() / 2                                      # 글자 색을 결정할 기준값을 정한다.
    for i in range(cm.shape[0]):                                  # 행렬의 각 행을 순회한다.
        for j in range(cm.shape[1]):                              # 행렬의 각 열을 순회한다.
            ax.text(j, i, int(cm[i, j]), ha="center", va="center",  # 각 칸에 개수를 적는다.
                    color="white" if cm[i, j] > threshold else "black")  # 배경이 진하면 흰 글씨로 표시한다.

    fig.colorbar(image)                                           # 색과 수치의 관계를 보여주는 컬러바를 추가한다.
    fig.tight_layout()                                            # 여백을 정리한다.
    save_path.parent.mkdir(parents=True, exist_ok=True)           # 저장 폴더가 없으면 만든다.
    fig.savefig(save_path, dpi=120)                               # 혼동 행렬을 이미지 파일로 저장한다.
    plt.close(fig)                                                # figure를 닫는다.
