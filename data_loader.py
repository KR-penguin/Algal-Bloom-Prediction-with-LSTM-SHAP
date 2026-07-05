# data_loader.py
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from config import Config

class AlgaeDataset(Dataset):
    """과거 3일 데이터를 input으로, 현재 녹조 농도를 output으로 만드는 데이터셋"""
    def __init__(self, num_samples=100):
        # 🧪 데모를 위한 랜덤 가상 데이터 생성
        # X: [샘플 수, 타임스텝(3일), 특성 수(10개)]
        self.X = np.random.rand(num_samples, Config.TIME_STEPS, Config.NUM_FEATURES).astype(np.float32)
        # y: [샘플 수, 1(녹조 농도)]
        self.y = np.random.rand(num_samples, Config.OUTPUT_DIM).astype(np.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return torch.tensor(self.X[idx]), torch.tensor(self.y[idx])

class AlgaeDataLoader:
    def __init__(self):
        self.dataset = AlgaeDataset()
        
    def get_loader(self):
        return DataLoader(self.dataset, batch_size=Config.BATCH_SIZE, shuffle=True)
    
    def get_all_data_tensor(self):
        # SHAP 분석용 전체 데이터 반환
        return torch.tensor(self.dataset.X).to(Config.DEVICE)