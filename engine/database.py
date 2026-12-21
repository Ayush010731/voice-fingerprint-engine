import json
import os
import numpy as np
from datetime import datetime
from typing import Dict, List


class VoiceprintDB:
    def __init__(self, db_path: str = "data/voiceprints.json"):
        self.db_path = db_path
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        self.speakers: Dict[str, dict] = self._load()

    def _load(self) -> Dict[str, dict]:
        if not os.path.exists(self.db_path):
            return {}
        with open(self.db_path, "r", encoding="utf-8") as f:
            raw_data = json.load(f)
        for name, info in raw_data.items():
            vec = np.array(info["centroid"], dtype=np.float32)
            info["centroid"] = self._normalize(vec)
        return raw_data

    def _save(self):
        serializable = {}
        for name, info in self.speakers.items():
            serializable[name] = {
                "centroid": info["centroid"].tolist(),
                "sample_count": info["sample_count"],
                "last_updated": info["last_updated"],
            }
        with open(self.db_path, "w", encoding="utf-8") as f:
            json.dump(serializable, f, indent=2)

    @staticmethod
    def _normalize(vec: np.ndarray) -> np.ndarray:
        norm = np.linalg.norm(vec)
        return vec / norm if norm > 0 else vec

    def add_or_update_speaker(self, name: str, new_embedding: np.ndarray, weight: float = 1.0):
        clean_name = name.strip()
        norm_emb = self._normalize(np.array(new_embedding, dtype=np.float32))

        if clean_name in self.speakers:
            record = self.speakers[clean_name]
            old_centroid = record["centroid"]
            count = record["sample_count"]

            updated_centroid = (old_centroid * count + norm_emb * weight) / (count + weight)
            record["centroid"] = self._normalize(updated_centroid)
            record["sample_count"] = count + 1
            record["last_updated"] = datetime.now().isoformat()
        else:
            self.speakers[clean_name] = {
                "centroid": norm_emb,
                "sample_count": 1,
                "last_updated": datetime.now().isoformat(),
            }

        self._save()

    def get_all_speakers(self) -> Dict[str, dict]:
        return self.speakers

    def list_names(self) -> List[str]:
        return list(self.speakers.keys())

    def reset(self):
        self.speakers = {}
        self._save()