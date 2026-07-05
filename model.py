# model.py
import torch
import torch.nn as nn
from config import Config

class AlgaeLSTM(nn.Module):
    def __init__(self):
        super(AlgaeLSTM, self).__init__()
        self.hidden_dim = Config.HIDDEN_DIM
        self.num_layers = Config.NUM_LAYERS
        
        # LSTM 레이어
        self.lstm = nn.LSTM(
            input_size=Config.NUM_FEATURES,
            hidden_size=Config.HIDDEN_DIM,
            num_layers=Config.NUM_LAYERS,
            batch_first=True  # 결과값이 [배치, 타임스텝, 히든차원]으로 나옴
        )
        
        # 예측용 Fully Connected 레이어 (MLP 구조와 동일)
        self.fc = nn.Linear(Config.HIDDEN_DIM, Config.OUTPUT_DIM)

    def forward(self, x):
        # x shape: [Batch, Time_steps, Features]
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_dim).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_dim).to(x.device)
        
        # LSTM 통과
        out, _ = self.lstm(x, (h0, c0))
        
        # 마지막 타임스텝(3일째)의 결과만 사용하여 녹조 농도 예측
        out = self.fc(out[:, -1, :]) 
        return out