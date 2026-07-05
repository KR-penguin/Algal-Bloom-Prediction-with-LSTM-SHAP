# main.py
import torch
import torch.nn as nn
import torch.optim as optim
import shap
import numpy as np

from config import Config
from data_loader import AlgaeDataLoader
from model import AlgaeLSTM

class AlgaePipeline:
    def __init__(self):
        self.data_loader_obj = AlgaeDataLoader()
        self.train_loader = self.data_loader_obj.get_loader()
        self.model = AlgaeLSTM().to(Config.DEVICE)
        self.criterion = nn.MSELoss()
        self.optimizer = optim.Adam(self.model.parameters(), lr=Config.LEARNING_RATE)

    def train(self):
        print("🚀 LSTM 모델 학습 시작...")
        self.model.train()
        for epoch in range(Config.EPOCHS):
            total_loss = 0
            for X_batch, y_batch in self.train_loader:
                X_batch, y_batch = X_batch.to(Config.DEVICE), y_batch.to(Config.DEVICE)
                
                self.optimizer.zero_grad()
                output = self.model(X_batch)
                loss = self.criterion(output, y_batch)
                loss.backward()
                self.optimizer.step()
                
                total_loss += loss.item()
            print(f"Epoch [{epoch+1}/{Config.EPOCHS}], Loss: {total_loss/len(self.train_loader):.4f}")

    def explain_with_shap(self):
        print("\n🔍 SHAP을 통한 모델 해석 시작...")
        self.model.eval()
        
        # SHAP에 들어갈 배경 데이터와 테스트 데이터 준비
        all_data = self.data_loader_obj.get_all_data_tensor()
        background = all_data[:20]  # 기준이 되는 배경 데이터 (보통 일부를 추출)
        test_data = all_data[20:25]  # 해석하고자 하는 샘플 5개
        
        # PyTorch 모델용 SHAP DeepExplainer 정의
        explainer = shap.DeepExplainer(self.model, background)
        
        # SHAP Value 계산 -> 형태: [1, 샘플수, 3(일), 10(특성)]
        shap_values = explainer.shap_values(test_data)
        
        # 3차원 시계열 SHAP을 시각화하기 편하게 2차원(샘플 수, 특성 수)으로 평균치 압축
        # '과거 3일 동안 각 특성이 평균적으로 준 영향력'을 도출
        shap_values_2d = np.mean(shap_values[0], axis=1) 
        test_data_2d = test_data.cpu().numpy().mean(axis=1)
        
        # 피처 이름 예시 생성
        feature_names = [
            'Temp', 'Water_Temp', 'Solar_Rad', 'Sun_Hours', 
            'Organic', 'Prev_Algae', 'Wind', 'Rain', 'Nutrients', 'pH'
        ]
        
        print("\n📊 [SHAP 결과 확인] 첫 번째 샘플의 특성별 기여도 (Shapley Values):")
        for name, val in zip(feature_names, shap_values_2d[0]):
            print(f"- {name}: {val:.4f}")
            
        # 💡 주석: 원래는 여기서 shap.summary_plot(shap_values_2d, test_data_2d, feature_names=feature_names)을 실행하여 그래프를 그립니다.

if __name__ == "__main__":
    pipeline = AlgaePipeline()
    pipeline.train()
    pipeline.explain_with_shap()