import torch
import torch.nn as nn
import torch.optim as optim

def hinge_d_loss(real_pred, fake_pred):
    loss_real = torch.mean(torch.relu(1.0 - real_pred))
    loss_fake = torch.mean(torch.relu(1.0 + fake_pred))
    return loss_real + loss_fake

def hinge_g_loss(fake_pred):
    return -torch.mean(fake_pred)

def ac_loss(logits, labels):
    criterion = nn.CrossEntropyLoss()
    return criterion(logits, labels)

# 예시 학습 loop는 너무 길어 생략. 필요하면 별도 요청 바람.
