 Voice Fingerprint & Speaker Diarization Engine

This project listens to multi-speaker audio recordings (meetings, podcasts, or calls) and automatically identifies who is speaking and when using their real names instead of generic labels like `SPEAKER_00` or `SPEAKER_01`.

* The first time someone speaks, it asks for their name once and saves their voiceprint.
* In future recordings, it automatically recognizes and tags returning speakers with confidence scores.
* If a voice is slightly uncertain, it asks for a quick confirmation to strengthen its memory over time.
* Outputs a structured JSON file with exact start/end timestamps (in seconds) for every spoken segment.

---

 How to Run in VS Code (After Cloning)

1. Clone repo and enter folder
git clone https://github.com/Ayush010731/voice-fingerprint-engine.git
cd voice-fingerprint-engine

 2. Create and activate virtual environment
python -m venv venv
.\venv\Scripts\Activate.ps1

3. Install dependencies
pip install -r requirements.txt

4. Create .env file from template (then open .env and paste your real HF_TOKEN)
Copy-Item .env.example .env

# 5. Run the project
python cli.py

Prerequisites
- Python 3.10 or 3.11 recommended
- FFmpeg installed on your system (required for `.mp3` / `.m4a` / `.flac` audio files)
- Hugging Face Account with access accepted for `pyannote/speaker-diarization-3.1` and `pyannote/segmentation-3.0`
- Core Stack: `pyannote.audio`, `SpeechBrain (ECAPA-TDNN)`, `PyTorch`, `python-dotenv` (all installed automatically via `requirements.txt`)

Note: On the first run, the script will download the pretrained models automatically, so an active internet connection is required.


Sample Audio Files (`sample_audio/`)
* Supported formats: `.wav`, `.mp3`, `.m4a`, and `.flac` (`.wav` works out of the box; other formats need FFmpeg).
* Test files included:
  * `exact_1.wav` and `exact_2.wav` — Sample audio clips to test saving a voice and recognizing it later.
  * `exact_1_tagged.json` and `exact_2_tagged.json` — Example results showing who spoke and at what second (starting from `0.0s` of each clip).
  * Extra sample clips (`meeting1`, `meeting2`, `nikhil_balaji_1`, `nikhil_balaji_2`) are also included with their output JSON files.
* Testing your own audio:** Just put your audio file inside the `sample_audio/` folder and run `python cli.py`[cite: 1, 2, 3].
  
