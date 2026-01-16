import os
import torch
import pandas as pd
from torch.utils.data import DataLoader
from torchvision import transforms
from code_template import build_model, RetinaMultiLabelDataset
from submit import OnsiteTestDataset, generate_submission
from helpers.utils import evaluate_model, get_stats_df

def run_task_1_1(backbone, pretrained_path, offsite_csv, offsite_img_dir, onsite_csv_template, onsite_img_dir):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*30}\nRunning Task 1.1: {backbone}\n{'='*30}")

    # Create the output directory if it doesn't exist
    output_dir = os.path.join("outputs", "task1_1")
    os.makedirs(output_dir, exist_ok=True)

    # 1. Setup Model and Load Pretrained Weights
    model = build_model(backbone, num_classes=3, pretrained=False).to(device)
    state_dict = torch.load(pretrained_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()

    # 2. Setup Transforms
    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    # OFFSITE EVALUATION
    offsite_ds = RetinaMultiLabelDataset(offsite_csv, offsite_img_dir, transform)
    offsite_loader = DataLoader(offsite_ds, batch_size=32, shuffle=False, num_workers=4)
    
    results = evaluate_model(model, offsite_loader, device)
    
    report_filename = f"task1_1_{backbone}_offsite_report.txt"
    report_path = os.path.join(output_dir, report_filename)
    
    with open(report_path, "w") as f:
        f.write(f"Task 1.1: No Fine-Tuning - {backbone}\n")
        f.write("="*40 + "\n")
        for disease, metrics in results.items():
            if disease != "Average_F1":
                f.write(f"\n{disease} Metrics:\n")
                for m_name, val in metrics.items():
                    f.write(f"  {m_name:<10}: {val:.4f}\n")
        f.write(f"\nOVERALL AVERAGE F1: {results['Average_F1']:.4f}\n")
    
    print(f"Offsite report saved to: {report_path}")

    # ONSITE PREDICTION (For Kaggle Submission)
    output_submission_name = f"task1_1_{backbone}_onsite_submission.csv"
    output_submission_path = os.path.join(output_dir, output_submission_name)
    
    generate_submission(
        backbone=backbone,
        model_path=pretrained_path,
        input_csv=onsite_csv_template,
        image_dir=onsite_img_dir,
        output_csv=output_submission_path
    )
    print(f"Onsite submission saved to: {output_submission_path}")

if __name__ == "__main__":
    config = {
        "offsite_csv": "offsite_test.csv",
        "offsite_img_dir": "./images/offsite_test",
        "onsite_template": "onsite_test_submission-original.csv",
        "onsite_img_dir": "./images/onsite_test",
        "models": [
            {
                "name": "efficientnet",
                "path": "./pretrained_backbone/ckpt_efficientnet_ep50.pt"
            },
            {
                "name": "resnet18",
                "path": "./pretrained_backbone/ckpt_resnet18_ep50.pt"
            }
        ]
    }

    for m in config["models"]:
        run_task_1_1(
            backbone=m["name"],
            pretrained_path=m["path"],
            offsite_csv=config["offsite_csv"],
            offsite_img_dir=config["offsite_img_dir"],
            onsite_csv_template=config["onsite_template"],
            onsite_img_dir=config["onsite_img_dir"]
        )