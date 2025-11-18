import os
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, datasets
from config import Config

def get_fruit_dataloader():
    cfg = Config()

    transform = transforms.Compose([
        transforms.Resize(cfg.image_size),
        transforms.CenterCrop(cfg.image_size),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
    ])

    dataset = datasets.ImageFolder(root=cfg.data_dir, transform=transform)
    dataloader = DataLoader(
        dataset, 
        batch_size=cfg.batch_size, 
        shuffle=True, 
        num_workers=cfg.num_workers, 
        pin_memory=True
    )

    return dataloader
