import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision


class LandmarkExtractor:
    """Une instance par vidéo : les horodatages doivent toujours croître."""

    def __init__(self):
        mode = vision.RunningMode.VIDEO
        self.hands = vision.HandLandmarker.create_from_options(
            vision.HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_path="models/hand_landmarker.task"),
                running_mode=mode, num_hands=2))
        self.pose = vision.PoseLandmarker.create_from_options(
            vision.PoseLandmarkerOptions(
                base_options=BaseOptions(model_asset_path="models/pose_landmarker_lite.task"),
                running_mode=mode))

    def __call__(self, frame_bgr, t_ms):
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        return (self.hands.detect_for_video(image, t_ms),
                self.pose.detect_for_video(image, t_ms))

    def close(self):
        self.hands.close()
        self.pose.close()


def read_video(path):
    """Produit (temps en ms, image) pour chaque image d'un fichier."""
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        yield int(i * 1000 / fps), frame
        i += 1
    cap.release()