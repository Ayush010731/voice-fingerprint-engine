import torch
import librosa
import numpy as np
from speechbrain.inference.speaker import EncoderClassifier


class VoiceEmbedder:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.classifier = EncoderClassifier.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb",
            savedir="pretrained_models/spkrec-ecapa-voxceleb",
            run_opts={"device": self.device},
        )

    @staticmethod
    def _filter_non_overlapping(target_speaker: str, all_segments: dict) -> list:
        """
        Sirf wahi segments rakhta hai jahan koi doosra speaker saath mein nahi bol raha,
        taaki voiceprint mein doosre ki awaaz mix na ho.
        """
        target_segs = all_segments.get(target_speaker, [])
        other_segs = [
            seg
            for spk, segs in all_segments.items()
            if spk != target_speaker
            for seg in segs
        ]

        clean_segs = []
        for s_start, s_end in target_segs:
            is_overlapped = False
            for o_start, o_end in other_segs:
                overlap = min(s_end, o_end) - max(s_start, o_start)
                if overlap > 0.25:  # 250ms se zyada overlap ho toh skip
                    is_overlapped = True
                    break
            if not is_overlapped:
                clean_segs.append((s_start, s_end))

        # Fallback: agar speaker hamesha overlap mein hi bola, toh original segments use karo
        return clean_segs if clean_segs else target_segs

    def extract_all_embeddings(self, audio_path: str, speaker_segments: dict, max_duration_sec: float = 45.0) -> dict:
        """
        Poori audio ko sirf EK baar load karke sabhi speakers ke clean voiceprints nikalta hai.
        """
        audio_np, fs = librosa.load(audio_path, sr=16000, mono=True)
        signal = torch.from_numpy(audio_np).unsqueeze(0)

        embeddings = {}

        for raw_id in speaker_segments:
            clean_segs = self._filter_non_overlapping(raw_id, speaker_segments)
            # Sabse lambe segments pehle lo (zyada clear speech hoti hai)
            sorted_segs = sorted(clean_segs, key=lambda x: (x[1] - x[0]), reverse=True)

            chunks = []
            collected_sec = 0.0

            for start, end in sorted_segs:
                dur = end - start
                if dur < 1.0:
                    continue
                start_sample = int(start * fs)
                end_sample = int(end * fs)
                chunks.append(signal[:, start_sample:end_sample])
                collected_sec += dur
                if collected_sec >= max_duration_sec:
                    break

            if not chunks:
                continue

            combined_audio = torch.cat(chunks, dim=1)
            with torch.no_grad():
                embedding = self.classifier.encode_batch(combined_audio)
                embeddings[raw_id] = embedding.squeeze().cpu().numpy()

        return embeddings