### Automated Meeting Minutes Generation
This project is an automated minutes of meeting (MoM) generator that uses OpenAI Whisper for audio transcription and T5 transformer for summarization. It also extracts meeting dates, times, and action items from the transcript, creating a clean and structured MoM report.

## Features
- Audio Transcription using Whisper (base) pretrained model.
- Summarization of meeting discussions using T5 (small).
- Date & Time Extraction for both current and next meetings.
- Action Items Detection using rule-based pattern extraction.
- Structured MoM Output for easy sharing and documentation.

## Final Project Structure

MoM_Generation/
│
├── weights/
│   ├── t5_small.pt                # Pretrained weights for T5 summarizer
│   └── base.pt                    # Whisper base weights
├── app.py                         # (Optional) REST API interface
├── contributor.md                 # Contribution guide
├── download_and_save_weights.py   # Script to fetch & store model weights
├── inference.py                   # Main CLI script for MoM generation
├── LICENSE.md
├── metadata.json
├── README.md                      # Project documentation
├── requirements.txt               # List of dependencies
└── .venv/                         # (Optional) Virtual environment

Download and save weights in weights folder through **download_and_save_weights.py** and run the **inference.py** script for MoM generation.

Run in terminal : **python download_and_save_weights.py** to get weights


## Installation

1️⃣ Create a virtual environment (recommended): python -m venv .venv

# On Windows:
.venv\Scripts\activate
# On Mac/Linux:
source .venv/bin/activate

2️⃣ Install dependencies: pip install -r requirements.txt

## Usage (Command-line Mode)

Generate minutes of meeting from an audio file:

python inference.py --audio_path path/to/audio.mp3

# Output includes:

- Transcribed text
- Summarized discussion
- Meeting date/time and next meeting info
- List of action items

# Input & Output Sample
Input:
- Audio file: meeting.mp3(Contains spoken meeting content)

Output: (in terminal)

📄 Minutes of Meeting

📅 Date: June 12, 2024
⏰ Time: 10:00 AM

📝 Summary of Discussion:
- Team progress reviewed...
- Roadblocks discussed...

📌 Action Items:
1. The design team should finalize the UI mockups.
2. QA needs to begin regression testing.

📅 Next Meeting:
June 19, 2024 at 11:00 AM

🕑 Generated on: 2025-06-28 23:17:00


## Model Details

Model	                        Purpose
  
Whisper(base)	        Transcribes meeting audio
T5-small	            Summarizes the transcript


### 📂 File/Folder | Description

|------------------------------|----------------------------------------------------------------------------|
| File/Folder                  | Description                                                                | 
|------------------------------|----------------------------------------------------------------------------|
| `weights/`                   | Contains pretrained model weights(whisper_base_state_dict.pt,t5_small.pt)  |
|                              |  downloaded with the help of download_and_save_weights.py
| `inference.py`               | CLI script to transcribe audio, extract details, and generate MoM.         |
| `app.py`                     | (Optional) FastAPI app for serving MoM generation via API.                 |
| `requirements.txt`           | List of Python dependencies required for the project.                      |
| `README.md`                  | Documentation file with setup and usage instructions.                      |
| `LICENSE.md`                 | Licensing terms and conditions for this project.                           |
| `contributor.md`             | Guidelines and information for project contributors.                       |
| `metadata.json`              | Project metadata like version, author info, etc.                           |
| `.venv/`                     | (Optional) Python virtual environment folder for isolated dependencies.    |
|------------------------------|----------------------------------------------------------------------------|