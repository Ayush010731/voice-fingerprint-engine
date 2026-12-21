import numpy as np
from typing import Tuple, Optional
from engine.database import VoiceprintDB


class VoiceMatcher:
    def __init__(
        self,
        db: VoiceprintDB,
        high_threshold: float = 0.78,
        low_threshold: float = 0.55,
    ):
        self.db = db
        self.high_threshold = high_threshold  # >= 78%: Auto-tag & auto-reinforce
        self.low_threshold = low_threshold    # 55% - 77%: Unsure -> Ask human

    @staticmethod
    def _cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
        a = vec_a / (np.linalg.norm(vec_a) + 1e-10)
        b = vec_b / (np.linalg.norm(vec_b) + 1e-10)
        return float(np.dot(a, b))

    @staticmethod
    def _to_confidence_pct(cosine_sim: float) -> float:
        """
        ECAPA-TDNN cosine similarity (-1 to 1, typically 0.2 to 0.95 for speech)
        ko readable 0% - 100% confidence score mein map karta hai.
        """
        clamped = max(0.0, min(1.0, cosine_sim))
        return round(clamped * 100, 1)

    def match(self, embedding: np.ndarray) -> Tuple[Optional[str], float, str]:
        """
        Returns:
            (best_match_name, confidence_percentage, status)
            status in ["AUTO_MATCH", "UNSURE", "UNKNOWN"]
        """
        speakers = self.db.get_all_speakers()
        if not speakers:
            return None, 0.0, "UNKNOWN"

        best_name = None
        best_sim = -1.0

        for name, info in speakers.items():
            sim = self._cosine_similarity(embedding, info["centroid"])
            if sim > best_sim:
                best_sim = sim
                best_name = name

        confidence = self._to_confidence_pct(best_sim)

        if best_sim >= self.high_threshold:
            return best_name, confidence, "AUTO_MATCH"
        elif best_sim >= self.low_threshold:
            return best_name, confidence, "UNSURE"
        else:
            return best_name, confidence, "UNKNOWN"

    def learn(self, name: str, embedding: np.ndarray, is_human_verified: bool = True):
        """
        Self-improvement step:
        - Human verification ko full weight (1.0) milta hai.
        - High-confidence auto-match ko lighter weight (0.5) milta hai taaki drift na ho.
        """
        weight = 1.0 if is_human_verified else 0.5
        self.db.add_or_update_speaker(name=name, new_embedding=embedding, weight=weight)