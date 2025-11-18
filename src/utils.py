from torchvision.utils import save_image
import torch

def get_fixed_noise_labels(num_classes, samples_per_class, z_dim, device):
    """
    고정된 노이즈와 라벨 생성 (학습 내내 같은 노이즈로 변화 과정을 보기 위함)
    """
    # 총 생성 개수 = 클래스 수 x 클래스당 샘플 수
    total_samples = num_classes * samples_per_class
    
    # 1. 노이즈 생성
    fixed_z = torch.randn(total_samples, z_dim).to(device)
    
    # 2. 라벨 생성 (0000... 1111... 2222... 순서로 정렬)
    # 이렇게 해야 저장했을 때 줄별로 과일 종류가 예쁘게 나뉩니다.
    fixed_labels = torch.tensor(
        [c for c in range(num_classes) for _ in range(samples_per_class)],
        dtype=torch.long
    ).to(device)
    
    fixed_labels_one_hot = torch.zeros(total_samples, num_classes, device=device)
    fixed_labels_one_hot.scatter_(1, fixed_labels.unsqueeze(1), 1)
    
    return fixed_z, fixed_labels

def save_sample_images(generator, z, labels, filepath, nrow):
    """
    이미지 저장 함수 (장점 통합 버전)
    - z: 잠재 벡터
    - labels: 컨디션 라벨
    - nrow: 한 줄에 몇 개의 이미지를 놓을지 (보통 samples_per_class와 맞춤)
    """
    generator.eval()
    with torch.no_grad():
        fake_images = generator(z, labels)
    
    # Torchvision의 안전한 정규화 기능 사용
    save_image(
        fake_images, 
        filepath, 
        nrow=nrow,                 # ★ 줄바꿈 기준 (클래스별 정렬 핵심)
        normalize=True,            # -1~1 -> 0~1 자동 변환
        value_range=(-1, 1)
    )
    
    generator.train()