import os
import torch
import torch.nn as nn
import pandas as pd
import numpy as np
from torch.utils.data import DataLoader
from torchvision import transforms, models
from tqdm import tqdm
from code_template import build_model, RetinaMultiLabelDataset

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

def build_se_resnet18(device, num_classes=3):
    """Builds a ResNet18 and injects SE blocks to match Task 3 architecture."""
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(512, num_classes)
    
    # Inject SE blocks exactly as done in Task 3
    model.layer1.add_module("se", SEBlock(64))
    model.layer2.add_module("se", SEBlock(128))
    model.layer3.add_module("se", SEBlock(256))
    model.layer4.add_module("se", SEBlock(512))
    
    return model.to(device)

def get_predictions(model, loader, device):
    model.eval()
    model_probs = []
    with torch.no_grad():
        for imgs, _ in tqdm(loader, desc="Inference"):
            logits = model(imgs.to(device))
            probs = torch.sigmoid(logits).cpu().numpy()
            model_probs.append(probs)
    return np.vstack(model_probs)

def run_ensemble_task4(model_paths, data_config, weights=None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    
    onsite_ds = RetinaMultiLabelDataset(data_config['onsite_csv'], data_config['onsite_img'], transform)
    onsite_loader = DataLoader(onsite_ds, batch_size=1, shuffle=False)

    all_model_scores = []

    for path in model_paths:
        print(f"Loading weights from: {path}")
        
        if "3.1" in path or "se" in path.lower():
            print("Detected SE-Architecture. Injecting SE Blocks...")
            model = build_se_resnet18(device)
        else:
            print("Detected Standard Architecture.")
            arch = "efficientnet" if "efficientnet" in path.lower() else "resnet18"
            model = build_model(arch, num_classes=3, pretrained=False).to(device)
        
        model.load_state_dict(torch.load(path, map_location=device))
        probs = get_predictions(model, onsite_loader, device)
        all_model_scores.append(probs)

    all_model_scores = np.array(all_model_scores)

    if weights is None or len(weights) != len(model_paths):
        print("Weight count mismatch or not provided. Using equal voting.")
        weights = np.ones(len(model_paths)) / len(model_paths)
    
    w_expanded = np.array(weights)[:, np.newaxis, np.newaxis]
    weighted_avg_probs = np.sum(all_model_scores * w_expanded, axis=0)
    final_preds_avg = (weighted_avg_probs >= 0.5).astype(int)

    df_template = pd.read_csv(data_config['onsite_csv'])
    df_avg = df_template.copy()
    df_avg[['D', 'G', 'A']] = final_preds_avg
    df_avg.to_csv("task4_ensemble_weighted_avg.csv", index=False)
    print("Ensemble results saved to task4_ensemble_weighted_avg.csv")

if __name__ == "__main__":
    my_best_checkpoints = [
        "./pretrained_backbone/resnet18_task_3.1_best.pt",
        "./pretrained_backbone/resnet18_task_2_best_model.pt",
        "./pretrained_backbone/resnet18_full_fine_tuning.pt",
        "./pretrained_backbone/ckpt_resnet18_ep50.pt"
    ]

    data_paths = {
        "onsite_csv": "onsite_test_submission-original.csv",
        "onsite_img": "./images/onsite_test"
    }

    run_ensemble_task4(my_best_checkpoints, data_paths, weights=[0.4, 0.2, 0.2, 0.2])