# DeepVision: End-to-End Implementation of ViLT (Vision-and-Language Transformer)

## Project Overview
DeepVision is an end-to-end implementation of a cutting-edge multimodal AI model based on the ViLT research paper. It demonstrates the full pipeline from:
- Data loading with MSCOCO images and captions
- ViLT transformer model inference and training
- Model evaluation, visualization, and error analysis

This project showcases foundational skills in vision-and-language transformers, data processing, and multimodal deep learning.

## Setup Instructions

### Prerequisites
- Python 3.7+
- `pip` package manager

### Installing Dependencies
Run the following command to install necessary packages:
pip install torch torchvision transformers pillow tqdm

### Dataset
Download and extract the MSCOCO 2017 dataset into the project folder, maintaining the directory structure:
- `train2017/`
- `val2017/`
- `annotations/`

## Usage

### Training the Model
python train.py

### Evaluating the Model
python eval.py

### Running the Demo Notebook
Start Jupyter Notebook and open:
notebooks/DeepVision_ViLT_Demo.ipynb
Run the cells interactively to test inference and visualization.

## Summary of Findings
- Successfully implemented ViLT model for vision-language tasks using MSCOCO.
- Demonstrated multimodal inference with various questions and images.
- Visualized model attention to understand focus areas.
- Performed error analysis comparing model predictions with ground truth captions.

## Future Directions
- Fine-tuning ViLT on specific datasets for improved accuracy.
- Expanding to additional multimodal tasks like caption generation.
- Adding advanced visualization tools for deeper interpretability.

---

Feel free to raise issues or contribute to extend this foundational implementation!

