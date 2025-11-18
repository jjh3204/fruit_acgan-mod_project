import torch

def load_pretrained_weights(model, ckpt_path):
    # weights_only=False로 설정하여 checkpoint 로딩
    checkpoint = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    
    if 'model_state_dict' in checkpoint:
        state_dict = checkpoint['model_state_dict']
    else:
        state_dict = checkpoint

    model.load_pretrained(state_dict)
    print(f"Loaded pretrained weights from {ckpt_path}")
