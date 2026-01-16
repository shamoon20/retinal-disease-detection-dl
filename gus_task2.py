import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
from datetime import datetime
import itertools
import numpy as np

from code_template import build_model, RetinaMultiLabelDataset
from submit import generate_submission
from helpers.utils import evaluate_model
from helpers.trainer import save_plots

class FocalLoss(nn.Module):
    """
    Focal Loss reduces the relative loss for well-classified (easy) examples,
    putting more focus on hard-to-classify cases.
    """
    def __init__(self, alpha=1, gamma=2):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, inputs, targets):
        bce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
        pt = torch.exp(-bce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * bce_loss
        return focal_loss.mean()

def get_optimizer(model, name, lr):
    if name == 'adam':
        return optim.Adam(model.parameters(), lr=lr)
    return None

def run_experiment(backbone, pretrained_path, data_config, hparams, current_idx, total_idx):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    timestamp = datetime.now().strftime("%d-%m-%y_%H-%M")
    loss_tag = f"{hparams['loss_type']}"
    if hparams['loss_type'] == 'focal':
        loss_tag += f"_G{hparams['gamma']}"
    
    folder_name = f"{timestamp}_{backbone}_{loss_tag}_LR{hparams['lr']}_BS{hparams['batch_size']}"
    run_dir = os.path.join("outputs", "task_02", folder_name)
    os.makedirs(run_dir, exist_ok=True)
    
    print(f"\n" + "="*50)
    print(f"Experiment {current_idx}/{total_idx}")
    print(f"Task 2 | Model: {backbone} | Loss: {loss_tag} | LR: {hparams['lr']} | BS: {hparams['batch_size']}")
    print("="*50)

    # Data setup
    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    train_ds = RetinaMultiLabelDataset(data_config['train_csv'], data_config['train_img'], transform)
    val_ds = RetinaMultiLabelDataset(data_config['val_csv'], data_config['val_img'], transform)
    offsite_ds = RetinaMultiLabelDataset(data_config['offsite_csv'], data_config['offsite_img'], transform)
    
    train_loader = DataLoader(train_ds, batch_size=hparams['batch_size'], shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=hparams['batch_size'], shuffle=False)
    offsite_loader = DataLoader(offsite_ds, batch_size=hparams['batch_size'], shuffle=False)

    model = build_model(backbone, num_classes=3, pretrained=False).to(device)
    model.load_state_dict(torch.load(pretrained_path, map_location=device))
    for param in model.parameters():
        param.requires_grad = True

    # Loss Selection
    if hparams['loss_type'] == 'focal':
        criterion = FocalLoss(alpha=1, gamma=hparams['gamma'])
    elif hparams['loss_type'] == 'balanced':
        pos_weights = torch.tensor([1, 3.908, 5]).to(device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weights)
    else:
        criterion = nn.BCEWithLogitsLoss()

    optimizer = get_optimizer(model, name=hparams['optimizer'], lr=hparams['lr'])

    train_losses, val_losses = [], []
    best_val_loss = float('inf')
    ckpt_path = os.path.join(run_dir, "best_model.pt")

    for epoch in range(hparams['epochs']):
        model.train()
        running_loss = 0.0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(imgs), labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * imgs.size(0)
        
        train_loss = running_loss / len(train_loader.dataset)
        
        model.eval()
        v_loss = 0.0
        with torch.no_grad():
            for imgs, labels in val_loader:
                v_loss += criterion(model(imgs.to(device)), labels.to(device)).item() * imgs.size(0)
        
        val_loss = v_loss / len(val_loader.dataset)
        train_losses.append(train_loss)
        val_losses.append(val_loss)

        if (epoch + 1) % 10 == 0:
            print(f"   Epoch {epoch+1}/{hparams['epochs']} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), ckpt_path)

    save_plots(train_losses, val_losses, backbone, run_dir)
    model.load_state_dict(torch.load(ckpt_path))
    offsite_results = evaluate_model(model, offsite_loader, device)
    
    with open(os.path.join(run_dir, "offsite_results.txt"), "w") as f:
        f.write(f"Offsite Metrics:\n{offsite_results}")
        
    generate_submission(backbone, ckpt_path, data_config['onsite_csv'], data_config['onsite_img'], 
                        os.path.join(run_dir, "onsite_submission.csv"))

if __name__ == "__main__":
    models_to_test = [
        ("efficientnet", "./pretrained_backbone/efficientnet_full_fine_tuning.pt"),
        ("resnet18", "./pretrained_backbone/resnet18_full_fine_tuning.pt"),
        ("resnet18", "./pretrained_backbone/ckpt_resnet18_ep50.pt")
    ]

    data_paths = {
        "train_csv": "train.csv", "train_img": "./images/train",
        "val_csv": "val.csv", "val_img": "./images/val",
        "offsite_csv": "offsite_test.csv", "offsite_img": "./images/offsite_test",
        "onsite_csv": "onsite_test_submission-original.csv", "onsite_img": "./images/onsite_test"
    }

    search_space = {
        'loss_type': ['focal', 'balanced'],
        'gamma': [2.0, 3.0, 4.0, 5.0],
        'optimizer': ['adam'],
        'lr': [0.0009, 9e-05],
        'batch_size': [4, 32],
        'epochs': [50]
    }

    keys, values = zip(*search_space.items())
    all_combos = [dict(zip(keys, v)) for v in itertools.product(*values)]
    
    final_combos = []
    seen_balanced = set()
    for c in all_combos:
        if c['loss_type'] == 'balanced':
            balance_key = (c['optimizer'], c['lr'], c['batch_size'])
            if balance_key not in seen_balanced:
                final_combos.append(c)
                seen_balanced.add(balance_key)
        else:
            final_combos.append(c)

    total_runs = len(models_to_test) * len(final_combos)
    print(f"Grid Search initialized. Total experiments to run: {total_runs}")

    run_count = 1
    for backbone, ckpt in models_to_test:
        for combo in final_combos:
            run_experiment(backbone, ckpt, data_paths, combo, run_count, total_runs)
            run_count += 1

    print("\nAll experiments completed!")