"""데이터 전처리, 모델 학습, 평가, 저장을 수행하는 모듈."""

from __future__ import annotations

import copy
import os
import pickle
import random
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

torch.set_num_threads(1)  # 작은 실습 데이터에서는 CPU 스레드를 1개로 제한하여 실행 환경별 지연을 줄인다.
torch.backends.mkldnn.enabled = False  # 일부 CPU 환경에서 LSTM 연산이 오래 멈추는 문제를 피하기 위해 MKLDNN을 비활성화한다.
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, f1_score, precision_score, recall_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from app.config import Config
from app.data import load_sample_data
from app.model import TextLSTMClassifier
from app.preprocess import build_vocab, clean_text, encode_labels, pad_sequences, texts_to_sequences
from app.visualize import plot_confusion_matrix, plot_learning_curve

# 학습 곡선과 혼동 행렬, 평가 리포트를 저장할 프로젝트 루트의 outputs 폴더 경로이다.
OUTPUT_DIR = Path(__file__).resolve().parent.parent / "outputs"


def set_seed(seed: int) -> None:
    """학습 결과가 최대한 동일하게 재현되도록 난수를 고정한다."""

    random.seed(seed)              # 파이썬 random 모듈의 난수를 고정한다.
    np.random.seed(seed)           # NumPy 난수를 고정한다.
    torch.manual_seed(seed)        # PyTorch CPU 난수를 고정한다.


def evaluate(model: TextLSTMClassifier, loader: DataLoader, criterion: nn.Module) -> Tuple[float, float, List[int], List[int]]:
    """주어진 데이터로더에 대해 평균 손실, 정확도, 예측값, 정답값을 계산한다."""

    model.eval()                                                  # 평가 모드로 전환해 Dropout을 끈다.
    total_loss = 0.0                                              # 손실 합계를 저장할 변수를 초기화한다.
    preds: List[int] = []                                        # 예측 라벨을 모을 리스트를 준비한다.
    targets: List[int] = []                                      # 정답 라벨을 모을 리스트를 준비한다.
    with torch.no_grad():                                         # 평가에서는 기울기를 계산하지 않는다.
        for batch_x, batch_y in loader:                          # 미니배치 단위로 데이터를 꺼낸다.
            logits = model(batch_x)                              # 각 샘플의 클래스 점수를 계산한다.
            total_loss += criterion(logits, batch_y).item()      # 배치 손실을 누적한다.
            preds.extend(torch.argmax(logits, dim=1).tolist())   # 가장 높은 점수의 클래스를 예측값으로 모은다.
            targets.extend(batch_y.tolist())                     # 정답 라벨을 모은다.
    avg_loss = total_loss / len(loader)                          # 배치 수로 나눠 평균 손실을 구한다.
    accuracy = accuracy_score(targets, preds)                    # 정확도를 계산한다.
    return avg_loss, accuracy, preds, targets                    # 손실, 정확도, 예측값, 정답값을 반환한다.


def train_model(config: Config) -> Tuple[TextLSTMClassifier, Dict[str, object]]:
    """샘플 BBC 기사 데이터를 사용해 LSTM 문서 분류 모델을 학습한다."""

    set_seed(config.random_state)                                      # 실험 재현성을 위해 난수를 고정한다.
    raw_texts, labels = load_sample_data()                             # 기사 문장과 카테고리 라벨을 불러온다.
    cleaned_texts = [clean_text(text) for text in raw_texts]           # 각 기사 문장에 대해 정제와 제외어 처리를 수행한다.
    vocab = build_vocab(cleaned_texts, config.max_vocab)               # 학습 데이터 기준으로 단어 사전을 만든다.
    sequences = texts_to_sequences(cleaned_texts, vocab)               # 정제된 문장을 정수 토큰 시퀀스로 변환한다.
    x = pad_sequences(sequences, config.max_len)                       # 모든 기사 길이를 동일하게 패딩한다.
    y, label_to_id, id_to_label = encode_labels(labels)                # 문자열 카테고리를 정수 라벨로 변환한다.

    x_train, x_test, y_train, y_test = train_test_split(               # 학습용 입력, 평가용 입력, 학습용 정답, 평가용 정답으로 사분할한다.
        x, y, test_size=config.test_size, random_state=config.random_state, stratify=y
    )

    train_dataset = TensorDataset(torch.tensor(x_train), torch.tensor(y_train)) # NumPy 배열을 PyTorch 학습 데이터셋으로 변환한다.
    test_dataset = TensorDataset(torch.tensor(x_test), torch.tensor(y_test))    # 평가 데이터도 PyTorch 데이터셋으로 변환한다.
    train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True) # 학습 데이터를 미니배치 단위로 섞어 공급한다.
    test_loader = DataLoader(test_dataset, batch_size=config.batch_size)                 # 평가 데이터는 순서대로 공급한다.

    model = TextLSTMClassifier(                                      # LSTM 기반 텍스트 분류 모델을 생성한다.
        vocab_size=len(vocab), embed_dim=config.embed_dim, hidden_dim=config.hidden_dim, num_classes=len(label_to_id)
    )
    criterion = nn.CrossEntropyLoss()                                # 다중 분류 손실함수를 생성한다.
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay) # 가중치 감쇠를 분리 적용하는 AdamW 최적화 알고리즘을 설정한다.

    history: Dict[str, List[float]] = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}  # epoch별 지표를 기록할 딕셔너리이다.
    best_val_acc = -1.0                                               # 지금까지 본 최고 검증 정확도를 저장한다.
    best_state = copy.deepcopy(model.state_dict())                    # 최고 성능 시점의 가중치를 보관한다.
    best_epoch = 0                                                    # 최고 성능이 나온 epoch 번호를 기록한다.
    epochs_no_improve = 0                                             # 검증 정확도가 개선되지 않은 연속 epoch 수를 센다.
    for epoch in range(1, config.epochs + 1):                         # 지정한 최대 epoch 수만큼 전체 학습 데이터를 반복 학습한다.
        model.train()                                                 # 모델을 학습 모드로 전환한다.
        total_loss = 0.0                                              # 한 epoch 동안의 손실 합계를 저장한다.
        for batch_x, batch_y in train_loader:                         # 미니배치 단위로 입력과 정답을 꺼낸다.
            optimizer.zero_grad()                                     # 이전 단계의 기울기를 초기화한다.
            logits = model(batch_x)                                   # 모델이 각 클래스 점수를 예측한다.
            loss = criterion(logits, batch_y)                         # 예측 점수와 정답 라벨을 비교하여 손실을 계산한다.
            loss.backward()                                           # 손실을 기준으로 각 가중치의 기울기를 계산한다.
            optimizer.step()                                          # 계산된 기울기를 사용하여 모델 가중치를 갱신한다.
            total_loss += loss.item()                                 # 현재 배치 손실을 누적한다.

        train_loss, train_acc, _, _ = evaluate(model, train_loader, criterion)  # 학습 데이터에 대한 손실과 정확도를 측정한다.
        val_loss, val_acc, _, _ = evaluate(model, test_loader, criterion)       # 검증 데이터에 대한 손실과 정확도를 측정한다.
        history["train_loss"].append(train_loss); history["train_acc"].append(train_acc)  # 학습 지표를 기록한다.
        history["val_loss"].append(val_loss); history["val_acc"].append(val_acc)          # 검증 지표를 기록한다.
        print(f"Epoch {epoch:02d}/{config.epochs} - train_loss: {train_loss:.4f} train_acc: {train_acc:.4f} "
              f"val_loss: {val_loss:.4f} val_acc: {val_acc:.4f}")     # epoch별 학습/검증 지표를 출력한다.

        if val_acc > best_val_acc:                                    # 검증 정확도가 이전 최고치를 넘으면
            best_val_acc = val_acc                                    # 최고 정확도를 갱신한다.
            best_state = copy.deepcopy(model.state_dict())            # 그 시점의 가중치를 최선으로 보관한다.
            best_epoch = epoch                                        # 최고 성능 epoch을 기록한다.
            epochs_no_improve = 0                                     # 개선이 있었으므로 정체 카운터를 초기화한다.
        else:                                                         # 개선이 없으면
            epochs_no_improve += 1                                    # 정체 카운터를 늘린다.
            if epochs_no_improve >= config.patience:                  # 정체가 patience만큼 이어지면
                print(f"조기 종료: {config.patience} epoch 동안 검증 정확도 개선 없음 (epoch {epoch})")  # 종료 사유를 알린다.
                break                                                 # 학습을 중단한다.

    model.load_state_dict(best_state)                                 # 검증 정확도가 가장 높았던 시점의 가중치를 복원한다.
    print(f"최고 검증 정확도 모델 복원: epoch {best_epoch} (val_acc {best_val_acc:.4f})")  # 어느 시점을 채택했는지 안내한다.
    _, accuracy, all_preds, all_targets = evaluate(model, test_loader, criterion)  # 복원한 모델로 최종 평가를 수행한다.
    class_names = [id_to_label[i] for i in range(len(id_to_label))]   # 라벨 ID 순서대로 카테고리명을 정렬한다.
    report = classification_report(all_targets, all_preds, target_names=class_names, zero_division=0)  # 상세 평가표 문자열을 만든다.
    macro_f1 = f1_score(all_targets, all_preds, average="macro")      # 클래스 균형을 보는 macro F1 점수를 계산한다.
    macro_precision = precision_score(all_targets, all_preds, average="macro", zero_division=0)  # macro 정밀도를 계산한다.
    macro_recall = recall_score(all_targets, all_preds, average="macro", zero_division=0)        # macro 재현율을 계산한다.

    print(f"평가 정확도: {accuracy:.4f}")                              # 평가 정확도를 출력한다.
    print(f"macro precision: {macro_precision:.4f} | macro recall: {macro_recall:.4f} | macro F1: {macro_f1:.4f}")  # 핵심 평가지표를 출력한다.
    print(report)                                                     # 클래스별 상세 평가표를 출력한다.

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)                     # 시각화/리포트 저장 폴더를 준비한다.
    plot_learning_curve(history, OUTPUT_DIR / "learning_curve.png")   # 학습/검증 손실·정확도 곡선을 저장한다.
    plot_confusion_matrix(all_targets, all_preds, class_names, OUTPUT_DIR / "confusion_matrix.png")  # 혼동 행렬을 저장한다.
    with open(OUTPUT_DIR / "classification_report.txt", "w", encoding="utf-8") as f:  # 평가 리포트를 텍스트로 저장할 파일을 연다.
        f.write(f"평가 정확도: {accuracy:.4f}\n")                      # 정확도를 기록한다.
        f.write(f"macro precision: {macro_precision:.4f} | macro recall: {macro_recall:.4f} | macro F1: {macro_f1:.4f}\n\n")  # macro 지표를 기록한다.
        f.write(report)                                              # 클래스별 평가표를 기록한다.
    print(f"시각화와 평가 리포트를 저장했습니다: {OUTPUT_DIR}")          # 저장 위치를 안내한다.

    os.makedirs(os.path.dirname(config.model_path), exist_ok=True)     # 모델 저장 폴더가 없으면 생성한다.
    torch.save(model.state_dict(), config.model_path)                  # 학습된 모델 가중치를 파일로 저장한다.
    with open(config.model_path.replace(".pt", "_meta.pkl"), "wb") as f: # 전처리와 예측에 필요한 부가 정보를 저장할 파일을 연다.
        pickle.dump({"vocab": vocab, "label_to_id": label_to_id, "id_to_label": id_to_label, "config": config}, f) # 사전과 라벨 정보를 저장한다.

    metadata = {"vocab": vocab, "label_to_id": label_to_id, "id_to_label": id_to_label,  # 호출자에게 반환할 메타데이터를 구성한다.
                "accuracy": accuracy, "macro_f1": macro_f1, "history": history}          # 정확도와 macro F1, 학습 기록도 함께 담는다.
    return model, metadata                                            # 학습된 모델과 메타데이터를 반환한다.
