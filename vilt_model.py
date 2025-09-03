from transformers import ViltProcessor, ViltForMaskedLM

# Load the processor and model (choose MLM or VQA based on your task)
processor = ViltProcessor.from_pretrained("dandelin/vilt-b32-mlm")
model = ViltForMaskedLM.from_pretrained("dandelin/vilt-b32-mlm")

def prepare_inputs(images, captions):
    # Converts images and captions into a batch of input tensors suitable for ViLT
    return processor(images=images, text=captions, padding="max_length", truncation=True, return_tensors="pt")
