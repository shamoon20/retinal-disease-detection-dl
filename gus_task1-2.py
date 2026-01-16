import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms

from code_template import build_model, RetinaMultiLabelDataset
from submit import generate_submission
from helpers.utils import evaluate_model
from helpers.trainer import set_parameter_requires_grad, save_plots

def run_classifier_tuning(backbone, pretrained_path, data_config):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = os.path.join("outputs", "task1_2")
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"\nStarting Task 1.2: Fine-tuning Classifier Only ({backbone})")

    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    train_ds = RetinaMultiLabelDataset(data_config['train_csv'], data_config['train_img'], transform)
    val_ds = RetinaMultiLabelDataset(data_config['val_csv'], data_config['val_img'], transform)
    
    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=4)

    # Build Model & Freeze Backbone
    model = build_model(backbone, num_classes=3, pretrained=False).to(device)
    model.load_state_dict(torch.load(pretrained_path, map_location=device))
    
    set_parameter_requires_grad(model, backbone)


    criterion = nn.BCEWithLogitsLoss()
    # Only optimize parameters that have requires_grad=True
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-3)

    train_losses, val_losses = [], []
    best_val_loss = float('inf')
    ckpt_path = os.path.join(output_dir, f"best_{backbone}_classifier.pt")

    # Training Loop
    epochs = 50
    for epoch in range(epochs):
        model.train()
        running_train_loss = 0.0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_train_loss += loss.item() * imgs.size(0)
        
        train_loss = running_train_loss / len(train_loader.dataset)
        
        # Validation
        model.eval()
        running_val_loss = 0.0
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                outputs = model(imgs)
                loss = criterion(outputs, labels)
                running_val_loss += loss.item() * imgs.size(0)
        
        val_loss = running_val_loss / len(val_loader.dataset)
        train_losses.append(train_loss)
        val_losses.append(val_loss)

        print(f"Epoch {epoch+1}/{epochs} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), ckpt_path)
            print(f"Checkpoint saved: {ckpt_path}")

    save_plots(train_losses, val_losses, backbone, output_dir)
    
    generate_submission(backbone, ckpt_path, data_config['onsite_csv'], data_config['onsite_img'], 
                        os.path.join(output_dir, f"{backbone}_onsite_submission.csv"))

if __name__ == "__main__":
    data_paths = {
        "train_csv": "train.csv", "train_img": "./images/train",
        "val_csv": "val.csv", "val_img": "./images/val",
        "onsite_csv": "onsite_test_submission-original.csv", "onsite_img": "./images/onsite_test"
    }
    
    run_classifier_tuning("efficientnet", "./pretrained_backbone/ckpt_efficientnet_ep50.pt", data_paths)
    run_classifier_tuning("resnet18", "./pretrained_backbone/ckpt_resnet18_ep50.pt", data_paths)