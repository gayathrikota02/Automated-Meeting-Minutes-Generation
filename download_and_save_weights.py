import whisper
import torch
import os
from transformers import T5ForConditionalGeneration
# Load model (will download if not already cached)
model = whisper.load_model("base")

# Save state dict
os.makedirs("weights", exist_ok=True)
torch.save(model.state_dict(), "weights/base.pt")

print("Weights saved successfully.")



model = T5ForConditionalGeneration.from_pretrained("t5-small")
torch.save(model.state_dict(), "weights/t5_small.pt")

print("T5 weights saved to weights/t5_small.pt")
