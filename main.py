import cv2

from config import DEVICE, ENET_MODEL_PATH
from models import ENetEmotionPerceiver
from models import create_face_landmarker
from processor import EmotionFrameProcessor
from state import TemporalEmotionState


def main():
    print(f"[INFO] Usando dispositivo: {DEVICE}")

    landmarker = create_face_landmarker()
    enet = ENetEmotionPerceiver(ENET_MODEL_PATH, DEVICE)
    temporal_state = TemporalEmotionState()
    processor = EmotionFrameProcessor(landmarker, enet, temporal_state)

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Erro ao abrir webcam.")
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Erro ao capturar frame.")
            break

        frame = cv2.resize(frame, (1280, 720))
        frame = cv2.flip(frame, 1)
        frame_out, _ = processor.process_frame(frame)

        cv2.imshow("ENet + MediaPipe + Triste-Neutro Override", frame_out)

        key = cv2.waitKey(1) & 0xFF
        if key == 27 or key == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
