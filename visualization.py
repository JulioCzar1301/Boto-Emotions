import cv2

from config import EMOTION_COLORS, MAIN_EMOTIONS, SHOW_SCORES_PANEL
from utils import get_winner


def draw_text(img, text, x, y, scale=0.65, color=(0, 255, 0), thickness=2):
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def get_emotion_color(emotion):
    return EMOTION_COLORS.get(emotion, (255, 255, 255))


def draw_detection_overlay(frame_out, bbox, emotion, confidence, smoothed_scores, mediapipe_scores, enet_scores, fused_scores, quality_info, debug_info):
    h, _, _ = frame_out.shape
    x1p, y1p, x2p, y2p = bbox
    color = get_emotion_color(emotion)

    cv2.rectangle(frame_out, (x1p, y1p), (x2p, y2p), color, 2)
    draw_text(frame_out, f"Final: {emotion} ({confidence:.2f})", x1p, max(30, y1p - 10), scale=0.75, color=color, thickness=2)

    if quality_info.get("quality_warning", False):
        msg = quality_info.get("quality_message", "Face pouco confiavel.")
        draw_text(frame_out, msg, 20, h - 35, scale=0.70, color=(0, 165, 255), thickness=2)

    if not SHOW_SCORES_PANEL:
        return

    mp_winner, mp_score = get_winner(mediapipe_scores)
    enet_winner, enet_score = get_winner(enet_scores)
    fused_winner, fused_score = get_winner(fused_scores)
    final_winner, final_score = get_winner(smoothed_scores)

    painel_x = 20
    painel_y = 30
    draw_text(frame_out, "Scores finais:", painel_x, painel_y, scale=0.65)

    for i, emo in enumerate(MAIN_EMOTIONS, start=1):
        val = smoothed_scores.get(emo, 0.0)
        draw_text(frame_out, f"{emo}: {val:.2f}", painel_x, painel_y + i * 24, scale=0.58, color=get_emotion_color(emo))

    y_extra = painel_y + (len(MAIN_EMOTIONS) + 2) * 24
    lines = [
        (f"MediaPipe sug.: {mp_winner} ({mp_score:.2f})", get_emotion_color(mp_winner)),
        (f"ENet sug.: {enet_winner} ({enet_score:.2f})", get_emotion_color(enet_winner)),
        (f"Fusao antes suav.: {fused_winner} ({fused_score:.2f})", get_emotion_color(fused_winner)),
        (f"Final suavizado: {final_winner} ({final_score:.2f})", get_emotion_color(final_winner)),
        (f"Quality warn: {quality_info.get('quality_warning', False)} | Penalty: {quality_info.get('quality_penalty_active', False)}", (255, 255, 255)),
        (f"Yaw:{quality_info.get('yaw', 0.0):.1f} Pitch:{quality_info.get('pitch', 0.0):.1f} Roll:{quality_info.get('roll', 0.0):.1f}", (255, 255, 255)),
        (f"FaceRatio:{quality_info.get('face_ratio', 0.0):.3f} Asym:{quality_info.get('face_asymmetry', 0.0):.2f}", (255, 255, 255)),
        (f"SadEv:{debug_info.get('sadness_evidence', 0.0):.2f} SadF:{debug_info.get('sadness_factor', 1.0):.2f}", (255, 255, 255)),
        (f"AngEv:{debug_info.get('anger_evidence', 0.0):.2f} AngF:{debug_info.get('anger_factor', 1.0):.2f}", (255, 255, 255)),
        (f"SadIntent:{debug_info.get('sadness_intent', 0.0):.2f} SadMouth:{debug_info.get('sad_mouth_signature', 0.0):.2f}", (255, 255, 255)),
        (f"SadFace:{debug_info.get('sad_face_pattern', 0.0):.2f} SadOverride:{debug_info.get('sadness_override_neutral', False)}", (255, 255, 255)),
        (f"AngIntent:{debug_info.get('anger_intent', 0.0):.2f} AngTens:{debug_info.get('anger_tension_signature', 0.0):.2f}", (255, 255, 255)),
        (f"SadStruct:{debug_info.get('sadness_structural', False)} AngStruct:{debug_info.get('anger_structural', False)} EyeNoise:{debug_info.get('eye_only_sadness_noise', False)}", (255, 255, 255)),
    ]

    for i, (text, text_color) in enumerate(lines):
        draw_text(frame_out, text, painel_x, y_extra + i * 22, scale=0.52 if i >= 4 else 0.55, color=text_color)
