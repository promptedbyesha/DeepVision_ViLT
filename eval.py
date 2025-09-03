import torch
from torch.utils.data import DataLoader
from vilt_model import processor, model
from dataloader import CocoCaptionDataset
from vilt_model import processor, model, prepare_inputs
from dataloader import CocoCaptionDataset

def evaluate(model, dataset_path, annotations_path, batch_size=8, num_batches=5):
    dataset = CocoCaptionDataset(dataset_path, annotations_path)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    model.eval()

    with torch.no_grad():
        for i, (images, captions) in enumerate(dataloader):
            inputs = processor(images=list(images), text=list(captions), return_tensors="pt", padding=True, truncation=True)
            outputs = model(**inputs)
            print("Ground Truth:")
            print(captions)
            print("Model Outputs (logits or predictions):")
            print(outputs.logits)
            if i >= num_batches - 1:
                break

if __name__ == "__main__":
    evaluate(model, "val2017", "annotations/captions_val2017.json")
