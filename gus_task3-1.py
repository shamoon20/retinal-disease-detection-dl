import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms, models
from datetime import datetime
import itertools
import numpy as np
import pandas as pd
from tqdm import tqdm

from code_template import RetinaMultiLabelDataset
from submit import generate_submission
from helpers.utils import evaluate_model
from helpers.trainer import save_plots

class SEBlock(nn.Module):
    def __init__(self, channel, reduction=16):
        super(SEBlock, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)

class FocalLoss(nn.Module):
    def __init__(self, alpha=1, gamma=2):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, inputs, targets):
        bce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
        pt = torch.exp(-bce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * bce_loss
        return focal_loss.mean()

def build_se_resnet18(pretrained_path, device, num_classes=3):
    """ Builds ResNet18, injects SE blocks, and loads pretrained weights. """
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(512, num_classes)
    
    print(f"Loading weights from {pretrained_path}")
    model.load_state_dict(torch.load(pretrained_path, map_location=device))
    
    model.layer1.add_module("se", SEBlock(64))
    model.layer2.add_module("se", SEBlock(128))
    model.layer3.add_module("se", SEBlock(256))
    model.layer4.add_module("se", SEBlock(512))
    
    return model.to(device)

def generate_se_submission(model, data_config, device, save_path):
    """Custom submission generator that supports the SE architecture and saves binary 0/1."""
    model.eval()
    
    df = pd.read_csv(data_config['onsite_csv'])
    
    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    
    from code_template import RetinaMultiLabelDataset
    onsite_ds = RetinaMultiLabelDataset(data_config['onsite_csv'], data_config['onsite_img'], transform)
    onsite_loader = DataLoader(onsite_ds, batch_size=1, shuffle=False)

    predictions = []
    print(f"Generating Kaggle submission file (Binary 0/1)...")
    
    with torch.no_grad():
        for imgs, _ in tqdm(onsite_loader):
            imgs = imgs.to(device)
            logits = model(imgs)
            probs = torch.sigmoid(logits).cpu().numpy()[0]
            
            preds = (probs >= 0.5).astype(int)
            predictions.append(preds)

    pred_arr = np.array(predictions)
    
    df['D'] = pred_arr[:, 0].astype(int)
    df['G'] = pred_arr[:, 1].astype(int)
    df['A'] = pred_arr[:, 2].astype(int)
    
    df.to_csv(save_path, index=False)
    print(f"Onsite submission saved to: {save_path}")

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
    
    folder_name = f"{timestamp}_SE_{backbone}_{loss_tag}_LR{hparams['lr']}_BS{hparams['batch_size']}"
    run_dir = os.path.join("outputs", "task_03_1", folder_name)
    os.makedirs(run_dir, exist_ok=True)
    
    print(f"\n" + "="*50)
    print(f"Task 3.1 | Experiment {current_idx}/{total_idx}")
    print(f"Model: SE-{backbone} | Loss: {loss_tag} | LR: {hparams['lr']}")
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

    model = build_se_resnet18(pretrained_path, device)
    for param in model.parameters():
        param.requires_grad = True

    if hparams['loss_type'] == 'focal':
        criterion = FocalLoss(alpha=1, gamma=hparams['gamma'])
    elif hparams['loss_type'] == 'balanced':
        pos_weights = torch.tensor([1.0, 3.908, 5.0]).to(device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weights)
    else:
        criterion = nn.BCEWithLogitsLoss()

    optimizer = get_optimizer(model, name=hparams['optimizer'], lr=hparams['lr'])

    train_losses, val_losses = [], []
    best_val_loss = float('inf')
    ckpt_path = os.path.join(run_dir, "best_model_se.pt")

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

    save_plots(train_losses, val_losses, f"SE-{backbone}", run_dir)
    model.load_state_dict(torch.load(ckpt_path))
    offsite_results = evaluate_model(model, offsite_loader, device)
    
    with open(os.path.join(run_dir, "offsite_results.txt"), "w") as f:
        f.write(f"Offsite Metrics:\n{offsite_results}")
        
    onsite_save_path = os.path.join(run_dir, "onsite_submission.csv")
    generate_se_submission(model, data_config, device, onsite_save_path)

if __name__ == "__main__":
    models_to_test = [
        #("resnet18", "./pretrained_backbone/ckpt_resnet18_ep50.pt"),
        #("resnet18", "./pretrained_backbone/resnet18_full_fine_tuning.pt"),
        ("resnet18", "./pretrained_backbone/resnet18_task_2_best_model.pt")
    ]

    data_paths = {
        "train_csv": "train.csv", "train_img": "./images/train",
        "val_csv": "val.csv", "val_img": "./images/val",
        "offsite_csv": "offsite_test.csv", "offsite_img": "./images/offsite_test",
        "onsite_csv": "onsite_test_submission-original.csv", "onsite_img": "./images/onsite_test"
    }

    search_space = {
        'loss_type': ['balanced'],
        'gamma': [2.0],
        'optimizer': ['adam'],
        'lr': [1e-05, 5e-05, 9e-05],
        'batch_size': [4, 8, 16, 32],
        'epochs': [50]
    }

    keys, values = zip(*search_space.items())
    all_combos = [dict(zip(keys, v)) for v in itertools.product(*values)]
    
    total_runs = len(models_to_test) * len(all_combos)
    print(f"📊 Task 3.1 SE initialized. Total experiments: {total_runs}")

    run_count = 1
    for backbone, ckpt in models_to_test:
        for combo in all_combos:
            run_experiment(backbone, ckpt, data_paths, combo, run_count, total_runs)
            run_count += 1

    print("\nTask 3.1 experiments completed!")