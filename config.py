# config.py
import torch

class Config:
    # 데이터 관련 설정
    NUM_FEATURES = 10  # 기온, 수온, 일사량, 유기물, 풍속, 영양염류 등 총 개수
    TIME_STEPS = 3     # 과거 3일 데이터
    
    # 모델 하이퍼파라미터
    HIDDEN_DIM = 64
    OUTPUT_DIM = 1
    NUM_LAYERS = 2
    
    # 학습 설정
    EPOCHS = 10
    BATCH_SIZE = 16
    LEARNING_RATE = 0.001
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")