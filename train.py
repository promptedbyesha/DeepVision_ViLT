import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from vilt_model import processor, model
from dataloader import CocoCaptionDataset
from vilt_model import processor, model, prepare_inputs
from dataloader import CocoCaptionDataset


dataset = CocoCaptionDataset('train2017', 'annotations/captions_train2017.json')
dataloader = DataLoader(dataset, batch_size=8, shuffle=True)

optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5)

model.train()
for epoch in range(3):
    for images, captions in tqdm(dataloader):
        inputs = processor(images=list(images), text=list(captions), return_tensors="pt", padding=True, truncation=True)
        outputs = model(**inputs, labels=inputs.input_ids)
        loss = outputs.loss
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        print("Batch loss:", loss.item())
