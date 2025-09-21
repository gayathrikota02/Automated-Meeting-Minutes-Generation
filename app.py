from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse
import whisper
from transformers import T5ForConditionalGeneration, T5Tokenizer
import torch
import warnings
from datetime import datetime
import re
import tempfile
import os

# Suppress warnings and transformer logs
from transformers import logging
logging.set_verbosity_error()
warnings.filterwarnings("ignore")

# Initialize FastAPI
app = FastAPI()

# Load models once at startup
print("Loading Whisper model...")
whisper_model = whisper.load_model("base")
whisper_model.load_state_dict(torch.load("weights/base.pt", map_location=torch.device('cpu')))
whisper_model.eval()

print("Loading T5 model...")
t5_model = T5ForConditionalGeneration.from_pretrained("t5-small")
t5_model.load_state_dict(torch.load("weights/t5_small.pt", map_location=torch.device('cpu')))
tokenizer = T5Tokenizer.from_pretrained("t5-small")


# --- Core functions (copied from inference.py) ---

def transcribe_audio(model, audio_path):
    result = model.transcribe(audio_path)
    return result["text"]

def extract_meeting_datetimes(transcript):
    date_pattern = r'(\d{1,2}(?:st|nd|rd|th)?\s+(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{4}|' \
                   r'(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2}(?:st|nd|rd|th)?(?:,\s*\d{4})?)'
    date_matches = re.findall(date_pattern, transcript, flags=re.IGNORECASE)

    time_pattern = r'(?:meeting\s*(?:started|began|was organized|commenced|held)?\s*(?:at|around))\s*(\d{1,2}(?::\d{2})?\s*(?:AM|PM|am|pm))'
    time_matches = re.findall(time_pattern, transcript, flags=re.IGNORECASE)

    meeting_date = date_matches[0].strip() if date_matches else 'Not specified'
    meeting_time = time_matches[0].strip() if time_matches else 'Not specified'

    next_meeting_pattern = r'(?:next meeting|upcoming meeting)\s*(?:on)?\s*([\w\s\d,]+)?\s*(?:at)?\s*(\d{1,2}[:.]?\d{0,2}\s*(?:AM|PM|am|pm)?)?'
    next_matches = re.findall(next_meeting_pattern, transcript, flags=re.IGNORECASE)

    next_meeting_date, next_meeting_time = 'Not specified', 'Not specified'
    if next_matches:
        next_match = next_matches[0]
        if next_match[0].strip():
            next_meeting_date = next_match[0].strip()
        if next_match[1].strip():
            next_meeting_time = next_match[1].strip()

    return meeting_date, meeting_time, next_meeting_date, next_meeting_time

def extract_action_items(transcript):
    pattern = r'((?:must|should|will|to be done|needs to|has to|to ensure|make sure).*?(\.|\n|$))'
    action_items = re.findall(pattern, transcript, flags=re.IGNORECASE)
    return [item[0].strip() for item in action_items]

def generate_mom(t5_model, tokenizer, transcript):
    date, time, next_date, next_time = extract_meeting_datetimes(transcript)
    action_items = extract_action_items(transcript)

    input_text = f"summarize: {transcript}"
    inputs = tokenizer(input_text, return_tensors="pt", truncation=True)
    summary_ids = t5_model.generate(
        inputs.input_ids,
        num_beams=4,
        min_length=50,
        max_length=1200,
        early_stopping=True
    )
    summary = tokenizer.decode(summary_ids[0], skip_special_tokens=True)

    mom_summary = f"""
📄 **Minutes of Meeting**

📅 **Date:** {date}
⏰ **Time:** {time}

📝 **Summary of Discussion:**
{summary}

📌 **Action Items:**
"""
    if action_items:
        for idx, item in enumerate(action_items, 1):
            mom_summary += f"{idx}. {item}\n"
    else:
        mom_summary += "- No specific action items recorded.\n"

    mom_summary += f"""

📅 **Next Meeting:** {next_date}
🕑 Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
"""
    return mom_summary


# --- API endpoint ---

@app.post("/generate_mom")
async def create_mom(file: UploadFile = File(...)):
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as tmp:
            tmp.write(await file.read())
            tmp_path = tmp.name

        transcript = transcribe_audio(whisper_model, tmp_path)
        mom_summary = generate_mom(t5_model, tokenizer, transcript)

        os.remove(tmp_path)

        return JSONResponse(content={"transcript": transcript, "MinutesOfMeeting": mom_summary})

    except Exception as e:
        return JSONResponse(content={"error": str(e)}, status_code=500)




