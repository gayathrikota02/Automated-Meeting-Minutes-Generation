import whisper
from transformers import T5ForConditionalGeneration, T5Tokenizer
import torch
import argparse
import warnings
import re
from datetime import datetime
from transformers import logging
logging.set_verbosity_error()  # or logging.set_verbosity_critical()

warnings.filterwarnings("ignore")

def load_whisper_model(weights_path):
   
    model = whisper.load_model("base")  # initialize architecture
    state_dict = torch.load("weights/base.pt", map_location=torch.device("cpu"))  # load weights from local file
    model.load_state_dict(state_dict)
    model.eval()
    return model



def transcribe_audio(model, audio_path):
    result = model.transcribe(audio_path)
    return result["text"]

def load_t5_model(weights_path):
    model = T5ForConditionalGeneration.from_pretrained("t5-small")
    model.load_state_dict(torch.load("weights/t5_small.pt", map_location=torch.device('cpu')))
    tokenizer = T5Tokenizer.from_pretrained("t5-small", legacy=True)
    return model, tokenizer



def extract_meeting_datetimes(transcript):
    # Capture patterns like "Meeting held on 12th June 2024 at 10 AM"
    date_pattern = r'(\d{1,2}(?:st|nd|rd|th)?\s+(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{4}|' \
               r'(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2}(?:st|nd|rd|th)?(?:,\s*\d{4})?)'


    date_matches = re.findall(date_pattern, transcript, flags=re.IGNORECASE)

    # Pattern to capture meeting start time phrases like "Meeting started at 10:00 AM"
    time_pattern = r'(?:meeting\s*(?:started|began|was organized|commenced|held)?\s*(?:at|around))\s*(\d{1,2}(?::\d{2})?\s*(?:AM|PM|am|pm))'
    time_matches = re.findall(time_pattern, transcript, flags=re.IGNORECASE)

    meeting_date = 'Not specified'
    meeting_time = 'Not specified'

    if date_matches:
        first_match = date_matches[0]
        if isinstance(first_match, tuple):
            if first_match[0].strip():
                meeting_date = first_match[0].strip()
            if first_match[1].strip():
                meeting_time = first_match[1].strip()
        else:
            if first_match.strip():
                meeting_date = first_match.strip()

    if time_matches:
        meeting_time = time_matches[0].strip()


    # For next meeting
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



def generate_mom(model, tokenizer, transcript):
    # Extract meeting and next meeting datetimes
    date, time, next_date, next_time = extract_meeting_datetimes(transcript)
    
    # Extract action items
    action_items = extract_action_items(transcript)


    # Summarize transcript using T5
    input_text = f"summarize: {transcript}"
    inputs = tokenizer(input_text, return_tensors="pt", truncation=True)
    summary_ids = model.generate(
        inputs.input_ids,
        num_beams=4,
        min_length=50,
        max_length=1200,  # practically unbounded
        early_stopping=True
    )
    summary = tokenizer.decode(summary_ids[0], skip_special_tokens=True)

    # Build Minutes of Meeting
    mom_summary = f"""
📄 **Minutes of Meeting**

📅 **Date:** {date}
⏰ **Time:** {time}

📝 **Summary of Discussion:**
{summary}

"""

    
    mom_summary += "\n📌 **Action Items:**\n"
    if action_items:
        for idx, item in enumerate(action_items, 1):
            mom_summary += f"{idx}. {item}\n"
    else:
        mom_summary += "- No specific action items recorded.\n"

    mom_summary += f"""

📅 **Next Meeting:**
    {next_date}


🕑 Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
"""
    return mom_summary



if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio_path", type=str, required=True)
    parser.add_argument("--whisper_weights_path", type=str, default="weights/base.pt")
    parser.add_argument("--t5_weights_path", type=str, default="weights/t5_small.pt")
    args = parser.parse_args()

    print("Loading Whisper model...")
    whisper_model = load_whisper_model(args.whisper_weights_path)
  

    transcript = transcribe_audio(whisper_model, args.audio_path)
    print("\nTranscript:\n", transcript)

    print("\nLoading T5 model...")
    t5_model, tokenizer = load_t5_model(args.t5_weights_path)
  

    mom = generate_mom(t5_model, tokenizer, transcript)
    print("\nGenerated Minutes of Meeting:\n", mom)
