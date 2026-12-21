import os
import torch
import librosa
import numpy as np
from dotenv import load_dotenv
from pyannote.audio import Pipeline
from collections import defaultdict

load_dotenv()


def load_audio_mono_16k(audio_path: str) -> tuple[torch.Tensor, int]:
    """Loads .wav, .mp3, .m4a, .flac, .ogg reliably on Windows/Linux/Mac without system FFmpeg."""
    try:
        audio_np, sr = librosa.load(audio_path, sr=16000, mono=True)
        return torch.from_numpy(audio_np).unsqueeze(0), sr
    except Exception:
        from pydub import AudioSegment
        import imageio_ffmpeg
        AudioSegment.converter = imageio_ffmpeg.get_ffmpeg_exe()
        sound = AudioSegment.from_file(audio_path).set_frame_rate(16000).set_channels(1)
        samples = np.array(sound.get_array_of_samples(), dtype=np.float32) / (1 << (8 * sound.sample_width - 1))
        return torch.from_numpy(samples).unsqueeze(0), 16000


class SpeakerDiarizer:
    def __init__(self, min_speakers: int = 1, max_speakers: int = 10):
        hf_token = os.getenv("HF_TOKEN")
        if not hf_token:
            raise ValueError("HF_TOKEN missing! Please add HF_TOKEN=your_token in .env file.")

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.pipeline = Pipeline.from_pretrained(
            "pyannote/speaker-diarization-3.1",
            token=hf_token,
        )
        self.pipeline.to(self.device)
        self.min_speakers = min_speakers
        self.max_speakers = max_speakers

    def diarize(self, audio_path: str):
        waveform, sample_rate = load_audio_mono_16k(audio_path)

        diarization = self.pipeline(
            {"waveform": waveform, "sample_rate": sample_rate},
            min_speakers=self.min_speakers,
            max_speakers=self.max_speakers,
        )

        annotation = getattr(diarization, "speaker_diarization", diarization)

        timeline = []
        speaker_segments = defaultdict(list)

        for turn, _, speaker in annotation.itertracks(yield_label=True):
            start = round(turn.start, 2)
            end = round(turn.end, 2)
            if (end - start) >= 0.4:
                timeline.append((start, end, speaker))
                speaker_segments[speaker].append((start, end))

        return timeline, dict(speaker_segments)