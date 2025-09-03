import os
import json
from PIL import Image
from torch.utils.data import Dataset

class CocoCaptionDataset(Dataset):
    def __init__(self, image_dir, caption_json, transform=None):
        self.image_dir = image_dir
        self.transform = transform
        with open(caption_json, 'r') as f:
            captions_data = json.load(f)
        self.image_info = captions_data['images']
        self.captions = captions_data['annotations']

    def __len__(self):
        return len(self.captions)

    def __getitem__(self, idx):
        caption_data = self.captions[idx]
        image_id = caption_data['image_id']
        caption = caption_data['caption']
        # Find image filename by id
        image_filename = next(img['file_name'] for img in self.image_info if img['id'] == image_id)
        image_path = os.path.join(self.image_dir, image_filename)
        image = Image.open(image_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, caption

# Example:
if __name__ == "__main__":
    dataset = CocoCaptionDataset("val2017", "annotations/captions_val2017.json")
    img, cap = dataset[0]
    print("Caption:", cap)
    img.show()
