import os

class Config:
    # 데이터셋 관련
    dataset = 'ffr-for-gan'  # 네가 사용할 데이터셋 이름 (예시)
    image_size = 128
    class_num = 3
    batch_size = 64
    num_workers = 4
    data_dir = './data/ffr-for-gan'

    # 학습 관련
    epochs = 300
    lr_g = 2e-4
    lr_d = 2e-4
    beta1 = 0.0
    beta2 = 0.9
    z_dim = 128

    # 체크포인트
    pretrained_G_path = './results/checkpoints/model=G-best-weights-step=6000.pth'
    pretrained_D_path = './results/checkpoints/model=D-best-weights-step=6000.pth'
    save_dir = './results'
    checkpoint_dir =  os.path.join(save_dir, 'checkpoints')
    sample_dir = os.path.join(save_dir, 'samples')

    # 기타
    device = 'cuda'  # 혹은 'cpu'
    log_interval = 100
    save_interval = 1  # iteration 단위
    save_sample_interval = 5
    save_checkpoint_interval = 10