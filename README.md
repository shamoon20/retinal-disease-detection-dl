# ODIR Retinal Disease Classification Project

This project focuses on the multi-label classification of retinal diseases (Diabetic Retinopathy, Glaucoma, and AMD) using the ODIR dataset. The project explores Transfer Learning, Advanced Loss Functions, Attention Mechanisms, and Ensemble Strategies.

## Project Structure

- **`helpers/`**: Contains utility scripts for model training logic (`trainer.py`), evaluation metrics (`utils.py`), and plotting.
- **`images/`**: The dataset directory (Training, Val, Offsite, and Onsite images).
- **`outputs/`**: Log files, plots, and results for various hyperparameter combinations and experimental runs.
- **`pretrained_backbone/`**: Stores the initial backbones provided by the instructor and the best-performing checkpoints from completed tasks.
- **`code_template.py`**: The foundational script provided for model building and dataset loading.
- **`gus_task#.py`**: Specific execution files for each task (Task 1 through Task 4).

## Environment Setup

Follow these steps to set up the environment with the exact versions used in development.

**Prerequisites:**
- Conda version: `25.5.1`
- Python version: `3.13.5`

1. **Create the Conda Environment:**
   ```bash
   conda create -n retinal_env python=3.13.5
   conda activate retinal_env
2. **Install Dependencies:** Ensure you are in the project root directory where requirements.txt is located.
`pip install -r requirements.txt`


## How to Run
Each experimental task is encapsulated in its own script. To run a specific task, use the following command format:
`python gus_task#.py`

Replace # with the specific task number (e.g., gus_task1_3.py, gus_task4.py).

**Tasks Overview:**
**Task 1:** Transfer Learning (Baseline, Frozen, and Full Fine-tuning).

**Task 2:** Handling Class Imbalance via Focal Loss and Class-Balanced Loss.

**Task 3:** Integration of Attention Mechanisms (SE-Blocks and Multi-head Attention).

**Task 4:** Advanced strategies including Transformer backbones, VAE augmentation, and Ensemble Learning.

## Results and Checkpoints
The best-performing weights for each stage are saved in the pretrained_backbone/ folder, while detailed metric logs (Precision, Recall, F1, Kappa) and loss curves for every run are automatically generated in the `outputs/` folder.