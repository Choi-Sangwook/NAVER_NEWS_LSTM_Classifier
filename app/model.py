"""PyTorch 기반 LSTM 기사 분류 모델 정의 모듈."""

from __future__ import annotations

import torch
from torch import nn


class TextLSTMClassifier(nn.Module):
    """Embedding, 양방향 LSTM, 풀링, Dropout, Linear 계층으로 구성된 텍스트 분류 모델."""

    def __init__(self, vocab_size: int, embed_dim: int, hidden_dim: int, num_classes: int) -> None:
        """모델에 필요한 계층을 생성한다."""

        super().__init__()                                                      # nn.Module의 초기화 로직을 실행한다.
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)     # 정수 토큰을 밀집 임베딩 벡터로 변환한다.
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True, bidirectional=True)  # 앞뒤 문맥을 모두 보는 양방향 LSTM 계층이다.
        self.dropout = nn.Dropout(p=0.5)                                        # 과적합을 줄이기 위해 일부 뉴런 출력을 무작위로 0으로 만든다.
        # 양방향(2배) 출력에 평균 풀링과 최대 풀링 결과를 이어 붙이므로 입력 차원은 hidden_dim * 2 * 2가 된다.
        self.fc = nn.Linear(hidden_dim * 4, num_classes)                        # 풀링 결과를 카테고리 개수만큼의 점수로 변환한다.

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """입력 토큰 배열을 받아 각 카테고리에 대한 예측 점수를 반환한다."""

        mask = (x != 0).unsqueeze(-1)                                           # 패딩(0) 위치를 걸러내기 위한 마스크를 만든다.
        embedded = self.embedding(x)                                            # [배치, 길이]를 [배치, 길이, 임베딩차원]으로 변환한다.
        outputs, _ = self.lstm(embedded)                                        # 모든 시점의 양방향 LSTM 출력을 얻는다.
        outputs = outputs.masked_fill(~mask, 0.0)                               # 패딩 위치의 출력을 0으로 만들어 풀링에서 제외한다.
        mean_pooled = outputs.sum(dim=1) / mask.sum(dim=1).clamp(min=1)         # 실제 토큰 길이로 나눠 평균 풀링을 계산한다.
        max_pooled = outputs.masked_fill(~mask, -1e9).max(dim=1).values         # 패딩을 매우 작은 값으로 만든 뒤 최대 풀링을 계산한다.
        pooled = torch.cat([mean_pooled, max_pooled], dim=1)                    # 평균과 최대 풀링 결과를 이어 붙인다.
        dropped = self.dropout(pooled)                                          # 과적합 방지를 위해 Dropout을 적용한다.
        logits = self.fc(dropped)                                               # 각 클래스에 대한 원시 점수(logit)를 계산한다.
        return logits                                                           # CrossEntropyLoss에 입력할 점수를 반환한다.
