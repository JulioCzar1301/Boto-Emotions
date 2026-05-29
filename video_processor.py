import csv
from pathlib import Path

import cv2

from config import DEVICE, ENET_MODEL_PATH, MAIN_EMOTIONS
from models import ENetEmotionPerceiver, create_face_landmarker
from processor import EmotionFrameProcessor
from state import TemporalEmotionState


# ============================================================
# CONFIGURAÇÕES
# ============================================================

#VIDEO_ROOT_FOLDER = r"/home/thaylor/boto/dataset_emocao/train_videos"
VIDEO_ROOT_FOLDER = r"/home/thaylor/boto/dataset_emocao/validation_videos"

OMG_LABELS_CSV = (
    r"/home/thaylor/boto/dataset_emocao/"
    r"dataset_emocao/OMGEmotionChallenge/"
    r"thaylor_ValidationVideos_filtrado_clean.csv"
)

OUTPUT_CSV = r"saida_teste/features_validation_por_frame_com_labels.csv"

SHOW_VIDEO = False

FRAME_SKIP = 1
MAX_FRAMES_PER_VIDEO = None

RESIZE_WIDTH = None
RESIZE_HEIGHT = None

VIDEO_EXTENSIONS = [".mp4", ".avi", ".mov", ".mkv", ".webm"]


# ============================================================
# CARREGAMENTO DOS RÓTULOS OMG
# ============================================================

def load_omg_labels(csv_path):
    labels = {}

    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)

        required_cols = {
            "video",
            "utterance",
            "arousal",
            "valence",
            "EmotionMaxVote"
        }

        missing = required_cols - set(reader.fieldnames)

        if missing:
            raise ValueError(
                f"Colunas ausentes no CSV OMG: {missing}"
            )

        for row in reader:
            video = row["video"].strip()
            utterance = row["utterance"].strip()

            key = (video, utterance)

            labels[key] = {
                "omg_video": video,
                "omg_utterance": utterance,
                "omg_arousal": row.get("arousal"),
                "omg_valence": row.get("valence"),
                "omg_emotion_max_vote": row.get("EmotionMaxVote"),
                "omg_start": row.get("start"),
                "omg_end": row.get("end"),
                "omg_link": row.get("link"),
            }

    return labels


# ============================================================
# BUSCA DE VÍDEOS
# ============================================================

def find_videos(root_folder):
    root = Path(root_folder)

    if not root.exists():
        raise FileNotFoundError(
            f"Pasta não encontrada: {root}"
        )

    videos = [
        path for path in root.rglob("*")
        if path.is_file()
        and path.suffix.lower() in VIDEO_EXTENSIONS
    ]

    return sorted(videos)


def get_video_key(video_path):
    """
    Estrutura esperada:

    train_videos/
        8c56c5ac5/
            utterance_1.mp4

    Retorna:
    ("8c56c5ac5", "utterance_1.mp4")
    """

    return video_path.parent.name, video_path.name


# ============================================================
# CONVERSÃO DO RESULTADO PARA LINHA CSV
# ============================================================

def flatten_result(
    result,
    frame_index,
    timestamp_sec,
    video_path,
    relative_video_path,
    label_info
):
    row = {
        "video_path": str(video_path),
        "relative_video_path": str(relative_video_path),

        "video_name": video_path.name,
        "video_stem": video_path.stem,
        "parent_folder": video_path.parent.name,

        "frame_index": frame_index,
        "timestamp_sec": timestamp_sec,

        "detected": result.get("detected", False),

        # Predição do modelo atual
        "my_model_prediction": result.get("emotion"),
        "my_model_confidence": result.get("confidence", 0.0),

        "history_updated": result.get(
            "history_updated",
            False
        ),
    }

    # Labels OMG
    row.update(label_info)

    # Scores emocionais
    for emo in MAIN_EMOTIONS:
        row[f"final_{emo}"] = (
            result.get("scores", {}).get(emo, 0.0)
        )

        row[f"enet_{emo}"] = (
            result.get("enet_scores", {}).get(emo, 0.0)
        )

        row[f"mp_{emo}"] = (
            result.get("mediapipe_scores", {}).get(emo, 0.0)
        )

        row[f"evidence_{emo}"] = (
            result.get("evidence", {}).get(emo, 0.0)
        )

    # Qualidade facial
    quality = result.get("quality", {})

    quality_keys = [
        "quality_warning",
        "quality_penalty_active",
        "yaw",
        "pitch",
        "roll",
        "face_ratio",
        "face_asymmetry",
        "max_asymmetry",
        "pose_warning",
        "pose_penalty_active",
        "distance_warning",
        "distance_penalty_active",
        "asymmetry_warning",
        "asymmetry_penalty_active",
    ]

    for key in quality_keys:
        row[f"quality_{key}"] = quality.get(
            key,
            None
        )

    # Debug
    debug = result.get("debug", {})

    debug_keys = [
        "smile",
        "frown",
        "brow_inner_up",
        "mouth_lower_down",
        "brow_down",
        "delta_brow_down",
        "mouth_press",
        "nose_sneer",
        "eye_squint",
        "eye_wide",
        "jaw_open",
        "happy_evidence",
        "sadness_evidence",
        "anger_evidence",
        "surprise_evidence",
        "sadness_intent",
        "effective_sadness_intent",
        "anger_intent",
        "effective_anger_intent",
        "sad_face_pattern",
        "sad_mouth_signature",
        "sad_brow_signature",
        "anger_tension_signature",
        "sadness_structural",
        "anger_structural",
        "sadness_override_neutral",
        "blink_like_noise",
        "eye_only_sadness_noise",
        "dominant_mp",
        "dominant_ev",
    ]

    for key in debug_keys:
        row[f"debug_{key}"] = debug.get(
            key,
            None
        )

    return row


# ============================================================
# PROCESSAMENTO DE UM VÍDEO
# ============================================================

def process_single_video(
    video_path,
    root_folder,
    processor,
    label_info
):
    print(f"\n[INFO] Processando: {video_path}")

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        print(
            f"[WARN] Não foi possível abrir: {video_path}"
        )
        return []

    fps = cap.get(cv2.CAP_PROP_FPS)

    if not fps or fps <= 0:
        fps = 30.0

    total_frames = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    original_width = int(
        cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    )

    original_height = int(
        cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    )

    rows = []

    frame_index = 0
    processed_count = 0

    relative_video_path = (
        video_path.relative_to(root_folder)
    )

    while True:
        ret, frame = cap.read()

        if not ret:
            break

        # Frame skip
        if frame_index % FRAME_SKIP != 0:
            frame_index += 1
            continue

        # Resize opcional
        if (
            RESIZE_WIDTH is not None
            and RESIZE_HEIGHT is not None
        ):
            frame = cv2.resize(
                frame,
                (RESIZE_WIDTH, RESIZE_HEIGHT)
            )

        timestamp_sec = frame_index / fps

        frame_out, result = (
            processor.process_frame(frame)
        )

        # Ignora frames sem rosto detectado
        if not result.get("detected", False):
            frame_index += 1
            continue

        row = flatten_result(
            result=result,
            frame_index=frame_index,
            timestamp_sec=timestamp_sec,
            video_path=video_path,
            relative_video_path=relative_video_path,
            label_info=label_info,
        )

        # Metadados extras
        row["fps"] = fps
        row["total_frames"] = total_frames

        row["original_width"] = original_width
        row["original_height"] = original_height

        row["frame_skip"] = FRAME_SKIP

        rows.append(row)

        processed_count += 1

        # Visualização
        if SHOW_VIDEO:
            cv2.imshow(
                "Video Processor",
                frame_out
            )

            key = cv2.waitKey(1) & 0xFF

            if key == 27 or key == ord("q"):
                break

        # Limite opcional
        if (
            MAX_FRAMES_PER_VIDEO is not None
            and processed_count >= MAX_FRAMES_PER_VIDEO
        ):
            break

        frame_index += 1

    cap.release()

    print(
        f"[INFO] Frames processados: {processed_count}"
    )

    return rows


# ============================================================
# MAIN
# ============================================================

def main():

    root_folder = Path(VIDEO_ROOT_FOLDER)

    output_csv = Path(OUTPUT_CSV)

    output_csv.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Carrega labels OMG
    omg_labels = load_omg_labels(
        OMG_LABELS_CSV
    )

    # Busca vídeos
    videos = find_videos(root_folder)

    if not videos:
        print(
            f"[WARN] Nenhum vídeo encontrado em: "
            f"{root_folder}"
        )
        return

    videos_with_labels = []
    videos_without_labels = []

    for video_path in videos:

        key = get_video_key(video_path)

        if key in omg_labels:
            videos_with_labels.append(video_path)
        else:
            videos_without_labels.append(video_path)

    print(f"[INFO] Dispositivo: {DEVICE}")
    print(f"[INFO] Pasta raiz: {root_folder}")

    print(
        f"[INFO] Total de vídeos encontrados: "
        f"{len(videos)}"
    )

    print(
        f"[INFO] Vídeos com label OMG: "
        f"{len(videos_with_labels)}"
    )

    print(
        f"[INFO] Vídeos sem label OMG: "
        f"{len(videos_without_labels)}"
    )

    # Salva lista de vídeos sem label
    sem_label_path = (
        output_csv.parent / "videos_sem_label.txt"
    )

    with sem_label_path.open(
        "w",
        encoding="utf-8"
    ) as f:

        for v in videos_without_labels:
            f.write(str(v) + "\n")

    if not videos_with_labels:
        print(
            "[WARN] Nenhum vídeo possui "
            "label correspondente."
        )
        return

    # Inicializa modelos
    landmarker = create_face_landmarker()

    enet = ENetEmotionPerceiver(
        ENET_MODEL_PATH,
        DEVICE
    )

    writer = None

    output_file = output_csv.open(
        "w",
        newline="",
        encoding="utf-8"
    )

    total_rows = 0

    try:

        for i, video_path in enumerate(
            videos_with_labels,
            start=1
        ):

            print(
                f"\n[INFO] Vídeo "
                f"{i}/{len(videos_with_labels)}"
            )

            key = get_video_key(video_path)

            label_info = omg_labels[key]

            temporal_state = (
                TemporalEmotionState()
            )

            processor = EmotionFrameProcessor(
                landmarker,
                enet,
                temporal_state
            )

            try:

                video_rows = process_single_video(
                    video_path=video_path,
                    root_folder=root_folder,
                    processor=processor,
                    label_info=label_info,
                )

            except Exception as e:

                print(
                    f"[ERRO] Falha ao processar "
                    f"{video_path}: {e}"
                )

                continue

            if not video_rows:
                continue

            # Inicializa writer
            if writer is None:

                fieldnames = sorted(
                    video_rows[0].keys()
                )

                writer = csv.DictWriter(
                    output_file,
                    fieldnames=fieldnames
                )

                writer.writeheader()

            # Salva incrementalmente
            writer.writerows(video_rows)

            output_file.flush()

            total_rows += len(video_rows)

    finally:

        output_file.close()

        if SHOW_VIDEO:
            cv2.destroyAllWindows()

    if total_rows == 0:

        print(
            "[WARN] Nenhum frame útil foi salvo."
        )

        return

    print(f"\n[INFO] CSV salvo em: {output_csv}")

    print(
        f"[INFO] Total de linhas: {total_rows}"
    )


if __name__ == "__main__":
    main()