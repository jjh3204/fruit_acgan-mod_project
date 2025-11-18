import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms, datasets, utils
from tqdm import tqdm  # tqdm 임포트

from config import Config
from generator import Generator
from discriminator import Discriminator
from model_loader import load_pretrained_weights
from losses import hinge_d_loss, hinge_g_loss, ac_loss
from dataset import get_fruit_dataloader
from utils import save_sample_images, get_fixed_noise_labels

def sample_noise_and_labels(batch_size, z_dim, class_num, device):
    z = torch.randn(batch_size, z_dim, device=device)
    labels = torch.randint(0, class_num, (batch_size,), device=device)
    one_hot_labels = torch.zeros(batch_size, class_num, device=device).scatter_(1, labels.unsqueeze(1), 1)
    return z, labels, one_hot_labels

def main():
    cfg = Config()
    device = torch.device(cfg.device if torch.cuda.is_available() else 'cpu')

    dataloader = get_fruit_dataloader()

    # 모델 초기화
    G = Generator(z_dim=cfg.z_dim, class_num=cfg.class_num).to(device)
    D = Discriminator(class_num=cfg.class_num).to(device)

    # pretrained checkpoint 로드
    load_pretrained_weights(G, cfg.pretrained_G_path)
    load_pretrained_weights(D, cfg.pretrained_D_path)

    # 옵티마이저
    opt_G = optim.Adam(G.parameters(), lr=cfg.lr_g, betas=(cfg.beta1, cfg.beta2))
    opt_D = optim.Adam(D.parameters(), lr=cfg.lr_d, betas=(cfg.beta1, cfg.beta2))

    # 고정 샘플 생성 (한 클래스당 8개)
    samples_per_class = 8
    fixed_z, fixed_labels = get_fixed_noise_labels(cfg.class_num, samples_per_class, cfg.z_dim, device)
    # fixed_labels를 one-hot으로 변환
    fixed_labels_one_hot = torch.zeros(fixed_labels.size(0), cfg.class_num, device=device)
    fixed_labels_one_hot.scatter_(1, fixed_labels.unsqueeze(1), 1)

    # tqdm 사용하여 학습 진행상황 시각화
    for epoch in range(cfg.epochs):
        # tqdm 사용하여 데이터셋 진행 표시
        epoch_loss_d = 0  # Discriminator loss
        epoch_loss_g = 0  # Generator loss
        with tqdm(dataloader, desc=f"Epoch {epoch+1}/{cfg.epochs}", ncols=100) as pbar:
            for real_imgs, real_labels in pbar:
                batch_size = real_imgs.size(0)
                real_imgs = real_imgs.to(device)
                real_labels = real_labels.to(device)

                # 생성자 입력
                z, fake_labels, fake_one_hot = sample_noise_and_labels(batch_size, cfg.z_dim, cfg.class_num, device)

                ### Discriminator 학습 ###
                D.train()
                G.eval()
                opt_D.zero_grad()

                real_preds, real_logits = D(real_imgs)
                d_loss_real = hinge_d_loss(real_preds, torch.zeros_like(real_preds))
                d_ac_loss_real = ac_loss(real_logits, real_labels)

                fake_imgs = G(z, fake_one_hot).detach()
                fake_preds, fake_logits = D(fake_imgs)
                d_loss_fake = hinge_d_loss(torch.zeros_like(fake_preds), fake_preds)
                d_ac_loss_fake = ac_loss(fake_logits, fake_labels)

                d_loss = d_loss_real + d_loss_fake + d_ac_loss_real + d_ac_loss_fake
                d_loss.backward()
                opt_D.step()

                ### Generator 학습 ###
                D.eval()
                G.train()
                opt_G.zero_grad()

                gen_imgs = G(z, fake_one_hot)
                gen_preds, gen_logits = D(gen_imgs)
                g_loss = hinge_g_loss(gen_preds)
                g_ac_loss = ac_loss(gen_logits, fake_labels)

                g_total_loss = g_loss + g_ac_loss
                g_total_loss.backward()
                opt_G.step()

                # epoch 손실 업데이트
                epoch_loss_d += d_loss.item()
                epoch_loss_g += g_total_loss.item()

                # tqdm 진행 상황 업데이트
                pbar.set_postfix(D_loss=d_loss.item(), G_loss=g_total_loss.item())

            # 에폭 종료 후 평균 손실 출력
            print(f"Epoch [{epoch+1}/{cfg.epochs}] D_loss: {epoch_loss_d / len(dataloader):.4f} G_loss: {epoch_loss_g / len(dataloader):.4f}")

            # 샘플 이미지 저장
            if (epoch + 1) % cfg.save_sample_interval == 0:
                os.makedirs(cfg.sample_dir, exist_ok=True)
                save_sample_images(
                    G, fixed_z, fixed_labels_one_hot,
                    filepath=os.path.join(cfg.sample_dir, f'samples_epoch_{epoch+1}.png'),
                    nrow=samples_per_class
                )
            if (epoch + 1) % cfg.save_checkpoint_interval == 0:
                os.makedirs(cfg.checkpoint_dir, exist_ok=True)
                # 체크포인트 저장
                torch.save(G.state_dict(), os.path.join(cfg.checkpoint_dir, f'G_epoch_{epoch+1}.pth'))
                torch.save(D.state_dict(), os.path.join(cfg.checkpoint_dir, f'D_epoch_{epoch+1}.pth'))

if __name__ == "__main__":
    main()
