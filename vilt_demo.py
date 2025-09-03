from transformers import ViltProcessor, ViltForQuestionAnswering
import torch
from PIL import Image

# Load pre-trained ViLT processor and model
processor = ViltProcessor.from_pretrained("dandelin/vilt-b32-finetuned-vqa")
model = ViltForQuestionAnswering.from_pretrained("dandelin/vilt-b32-finetuned-vqa")

# Example image and question (replace with your COCO image and any text prompt)
image = Image.open("val2017/000000039769.jpg")
question = "What animal is shown?"

# Prepare inputs
inputs = processor(image, question, return_tensors="pt")

# Run inference
outputs = model(**inputs)
logits = outputs.logits

# Get answer
predicted_answer_id = logits.argmax(-1).item()
answer = model.config.id2label[predicted_answer_id]
print("Answer:", answer)
