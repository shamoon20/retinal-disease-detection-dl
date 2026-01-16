import os
import torch
import pandas as pd
import numpy as np
from PIL import Image
from tqdm import tqdm
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader
from code_template import build_model 

class OnsiteTestDataset(Dataset):
    def __init__(self, df, image_dir, transform=None):
        self.df = df
        self.image_dir = image_dir
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        # Using iloc[idx, 0] ensures we get the filename regardless of column name
        img_name = self.df.iloc[idx, 0]
        img_path = os.path.join(self.image_dir, img_name)
        
        try:
            image = Image.open(img_path).convert("RGB")
            if self.transform:
                image = self.transform(image)
            return image, idx
        except Exception as e:
            # Return a dummy image or handle error if an image is missing
            print(f"Error loading {img_name}: {e}")
            return torch.zeros((3, 256, 256)), idx

def generate_submission(backbone, model_path, input_csv, image_dir, output_csv):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Load the template
    df = pd.read_csv(input_csv)
    
    # 2. Setup Model
    model = build_model(backbone, num_classes=3, pretrained=False)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()

    # 3. Setup Transforms
    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    # 4. Prepare DataLoader
    dataset = OnsiteTestDataset(df, image_dir, transform=transform)
    loader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=4)

    # 5. Inference loop
    all_preds = []
    print(f"Predicting on {device}...")
    
    with torch.no_grad():
        for imgs, _ in tqdm(loader, desc="Processing Batches"):
            imgs = imgs.to(device)
            logits = model(imgs)
            probs = torch.sigmoid(logits).cpu().numpy()
            
            # --- BINARY CONVERSION ---
            # Threshold at 0.5: If prob > 0.5, result is 1, else 0.
            preds = (probs > 0.5).astype(int)
            all_preds.extend(preds)

    # 6. ASSIGN AS INTEGERS
    # Assign the 0s and 1s to the dataframe
    df.iloc[:, 1:4] = all_preds

    # 7. FINAL SAVE
    # Ensure index=False and no extra formatting is needed for integers
    df.to_csv(output_csv, index=False)
    print(f"\nSuccessfully generated binary submission (0/1): {output_csv}")

if __name__ == "__main__":
    generate_submission(
        backbone="efficientnet",
        #model_path="./checkpoints/best_efficientnet.pt",
        model_path="./pretrained_backbone/ckpt_efficient.pt",
        input_csv="onsite_test_submission-original.csv",
        output_csv="final_onsite_submission.csv",
        image_dir="./images/onsite_test"
    )