import time

import cv2
import mediapipe as mp

from config import MAIN_EMOTIONS
from quality import get_head_pose_info, get_face_quality_info
from fusion import fuse_enet_with_mediapipe
from features import extract_mediapipe_evidence
from utils import normalize_scores
from visualization import draw_detection_overlay, draw_text


class EmotionFrameProcessor:

    def __init__(self, landmarker, enet, temporal_state):
        self.landmarker = landmarker
        self.enet = enet
        self.temporal_state = temporal_state

    def process_frame(self, frame_bgr):

        frame_out = frame_bgr.copy()

        rgb = cv2.cvtColor(
            frame_out,
            cv2.COLOR_BGR2RGB
        )

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        timestamp_ms = int(time.time() * 1000)

        result = self.landmarker.detect_for_video(
            mp_image,
            timestamp_ms
        )

        h, w, _ = frame_out.shape

        result_dict = {
            "emotion": None,
            "confidence": 0.0,
            "scores": {},
            "enet_scores": {},
            "mediapipe_scores": {},
            "debug": {},
            "detected": False,
            "bbox": None,
        }

        # =====================================================
        # SEM ROSTO DETECTADO
        # =====================================================

        if not result.face_landmarks:
            draw_text(
                frame_out,
                "Nenhum rosto detectado",
                20,
                30,
                scale=0.65
            )

            return frame_out, result_dict

        # =====================================================
        # POSE / LANDMARKS
        # =====================================================

        pose_info = get_head_pose_info(result)

        face_landmarks = result.face_landmarks[0]

        xs = [lm.x for lm in face_landmarks]
        ys = [lm.y for lm in face_landmarks]

        x1 = max(0, int(min(xs) * w))
        y1 = max(0, int(min(ys) * h))

        x2 = min(w - 1, int(max(xs) * w))
        y2 = min(h - 1, int(max(ys) * h))

        pad_x = int((x2 - x1) * 0.15)
        pad_y = int((y2 - y1) * 0.20)

        x1p = max(0, x1 - pad_x)
        y1p = max(0, y1 - pad_y)

        x2p = min(w - 1, x2 + pad_x)
        y2p = min(h - 1, y2 + pad_y)

        bbox = (x1p, y1p, x2p, y2p)

        # =====================================================
        # FACE CROP
        # =====================================================

        face_rgb = rgb[y1p:y2p, x1p:x2p]

        if face_rgb.size == 0:
            return frame_out, result_dict

        # =====================================================
        # ENET
        # =====================================================

        enet_scores, full_enet_scores = (
            self.enet.predict(face_rgb)
        )

        enet_scores = normalize_scores(
            enet_scores
        )

        # =====================================================
        # INICIALIZAÇÕES
        # =====================================================

        mediapipe_scores = {}

        debug_info = {}

        history_updated = False

        evidence_for_state = {
            emo: 0.0
            for emo in MAIN_EMOTIONS
        }

        quality_info = pose_info.copy()

        # =====================================================
        # MEDIAPIPE BLENDSHAPES
        # =====================================================

        if result.face_blendshapes:

            blend_dict = {
                bs.category_name: bs.score
                for bs in result.face_blendshapes[0]
            }

            quality_info = get_face_quality_info(
                bbox,
                w,
                h,
                blend_dict,
                pose_info
            )

            mp_evidence = extract_mediapipe_evidence(
                blend_dict,
                face_landmarks,
                self.temporal_state.feature_history
            )

            mediapipe_scores = {
                "happy": mp_evidence["happy"],
                "sadness": mp_evidence["sadness"],
                "anger": mp_evidence["anger"],
                "surprise": mp_evidence["surprise"],
                "neutral": mp_evidence["neutral"],
            }

            fused_scores, evidence_for_state, debug_info = (
                fuse_enet_with_mediapipe(
                    enet_scores,
                    mp_evidence,
                    quality_info
                )
            )

            history_updated = (
                self.temporal_state.update_feature_history_if_neutral(
                    features=mp_evidence["features"],
                    mediapipe_scores=mediapipe_scores,
                    enet_scores=enet_scores,
                    fused_scores=fused_scores,
                    quality_info=quality_info,
                )
            )

        # =====================================================
        # FALLBACK SOMENTE ENET
        # =====================================================

        else:

            fused_scores = enet_scores

            evidence_for_state = {
                "happy": enet_scores.get("happy", 0.0),
                "sadness": enet_scores.get("sadness", 0.0),
                "anger": enet_scores.get("anger", 0.0),
                "surprise": enet_scores.get("surprise", 0.0),
                "neutral": enet_scores.get("neutral", 0.0),
            }

            debug_info = quality_info

        # =====================================================
        # SUAVIZAÇÃO TEMPORAL
        # =====================================================

        smoothed_scores = (
            self.temporal_state.smooth_scores(
                fused_scores
            )
        )

        emotion, confidence = (
            self.temporal_state.update_emotion_state(
                smoothed_scores,
                evidence_for_state
            )
        )

        # =====================================================
        # OVERLAY
        # =====================================================

        draw_detection_overlay(
            frame_out=frame_out,
            bbox=bbox,
            emotion=emotion,
            confidence=confidence,
            smoothed_scores=smoothed_scores,
            mediapipe_scores=mediapipe_scores,
            enet_scores=enet_scores,
            fused_scores=fused_scores,
            quality_info=quality_info,
            debug_info=debug_info,
        )

        # =====================================================
        # RESULTADO FINAL
        # =====================================================

        result_dict = {
            "emotion": emotion,
            "confidence": confidence,

            "scores": smoothed_scores,

            "enet_scores": enet_scores,

            "mediapipe_scores": mediapipe_scores,

            "full_enet_scores": full_enet_scores,

            "evidence": evidence_for_state,

            "debug": debug_info,

            "history_updated": history_updated,

            "quality": quality_info,

            "detected": True,

            "bbox": bbox,
        }

        return frame_out, result_dict