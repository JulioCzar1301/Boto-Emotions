from collections import deque

from config import (
    ACTIVE_EMOTIONS,
    ALPHA,
    MAIN_EMOTIONS,
    SWITCH_MARGIN,
    SWITCH_PERSISTENCE,
    WINDOW_SIZE,
)
from utils import get_winner, normalize_scores


class TemporalEmotionState:
    def __init__(self):
        self.smooth_scores_state = {
            emo: 0.0 for emo in MAIN_EMOTIONS
        }

        self.feature_history = {
            "brow_down": deque(maxlen=WINDOW_SIZE),
            "mouth_press": deque(maxlen=WINDOW_SIZE),
            "nose_sneer": deque(maxlen=WINDOW_SIZE),
            "eye_squint": deque(maxlen=WINDOW_SIZE),
            "frown": deque(maxlen=WINDOW_SIZE),
            "mouth_lower_down": deque(maxlen=WINDOW_SIZE),
        }

        self.current_emotion = "neutral"
        self.candidate_emotion = None
        self.candidate_count = 0

    def smooth_scores(self, raw_scores):
        for emo in MAIN_EMOTIONS:
            v = raw_scores.get(emo, 0.0)

            self.smooth_scores_state[emo] = (
                ALPHA * v
                + (1 - ALPHA) * self.smooth_scores_state[emo]
            )

        return normalize_scores(
            self.smooth_scores_state.copy()
        )

    def update_feature_history_if_neutral(
        self,
        features,
        mediapipe_scores,
        enet_scores,
        fused_scores,
        quality_info,
    ):
        if quality_info.get("quality_penalty_active", False):
            return False

        fused_winner, _ = get_winner(fused_scores)

        max_enet_active = max(
            enet_scores.get(emo, 0.0)
            for emo in ACTIVE_EMOTIONS
        )

        max_mp_active = max(
            mediapipe_scores.get(emo, 0.0)
            for emo in ACTIVE_EMOTIONS
        )

        should_update = (
            mediapipe_scores.get("neutral", 0.0) > 0.45
            and enet_scores.get("neutral", 0.0) > 0.20
            and max_mp_active < 0.42
            and max_enet_active < 0.60
            and fused_winner == "neutral"
        )

        if not should_update:
            return False

        for key in self.feature_history:
            self.feature_history[key].append(features[key])

        return True

    def update_emotion_state(self, scores, evidence):
        winner, winner_score = get_winner(scores)

        current_score = scores.get(
            self.current_emotion,
            0.0
        )

        current_evidence = evidence.get(
            self.current_emotion,
            0.0
        )

        winner_evidence = evidence.get(
            winner,
            0.0
        )

        active_max = max(
            scores.get("happy", 0.0),
            scores.get("sadness", 0.0),
            scores.get("anger", 0.0),
            scores.get("surprise", 0.0),
        )

        if self.current_emotion == "anger":
            anger_evidence = evidence.get("anger", 0.0)
            neutral_score = scores.get("neutral", 0.0)

            if (
                anger_evidence < 0.18
                and neutral_score > 0.28
                and active_max < 0.40
            ):
                self.current_emotion = "neutral"
                self.candidate_emotion = None
                self.candidate_count = 0

                return self.current_emotion, neutral_score

        if (
            self.current_emotion == "neutral"
            and winner == "sadness"
        ):
            if (
                winner_evidence > 0.38
                and winner_score > current_score + 0.03
            ):
                self.current_emotion = "sadness"
                self.candidate_emotion = None
                self.candidate_count = 0

                return self.current_emotion, winner_score

        if winner == self.current_emotion:
            self.candidate_emotion = None
            self.candidate_count = 0

            return self.current_emotion, winner_score

        if self.current_emotion != "neutral":
            if self.current_emotion == "anger":
                still_valid = (
                    current_evidence > 0.32
                    and current_score > 0.32
                )
            elif self.current_emotion == "sadness":
                still_valid = (
                    current_evidence > 0.24
                    and current_score > 0.24
                )
            else:
                still_valid = (
                    current_evidence > 0.22
                    and current_score > 0.25
                )

            challenger_stronger = (
                winner_evidence > current_evidence + 0.08
            )

            if still_valid and not challenger_stronger:
                self.candidate_emotion = None
                self.candidate_count = 0

                return self.current_emotion, current_score

        score_advantage = (
            winner_score > current_score + SWITCH_MARGIN
        )

        evidence_advantage = (
            winner_evidence > current_evidence + 0.10
            and winner_score > current_score + 0.04
        )

        if score_advantage or evidence_advantage:
            if self.candidate_emotion == winner:
                self.candidate_count += 1
            else:
                self.candidate_emotion = winner
                self.candidate_count = 1

            needed_persistence = SWITCH_PERSISTENCE

            if winner_evidence > 0.35:
                needed_persistence = max(
                    2,
                    SWITCH_PERSISTENCE - 2
                )

            if winner == "sadness" and winner_evidence > 0.38:
                needed_persistence = 1

            if winner == "neutral" and current_evidence < 0.20:
                needed_persistence = max(
                    2,
                    SWITCH_PERSISTENCE - 2
                )

            if self.candidate_count >= needed_persistence:
                self.current_emotion = winner
                self.candidate_emotion = None
                self.candidate_count = 0

        else:
            self.candidate_emotion = None
            self.candidate_count = 0

        return (
            self.current_emotion,
            scores.get(self.current_emotion, 0.0)
        )