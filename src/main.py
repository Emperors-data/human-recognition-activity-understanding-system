"""
main.py - Human Recognition & Activity Understanding System

Observes people through a camera, recognizes who they are (AT&T faces),
understands their actions and movement (MPOSE2021-trained classifier),
and displays this clearly on the video.
"""

import cv2
import numpy as np
from collections import defaultdict, deque
import joblib

from src.detection.detector import HumanDetector
from src.face_recognition_module.face_recognizer import FaceRecognizer
#from src.pose_estimation.pose_estimator import PoseEstimator


class HumanRecognitionSystem:
    def __init__(self):
        # Core modules
        self.detector = HumanDetector()
        self.face_rec = FaceRecognizer()
        self.face_rec.load_or_create()
        #self.pose_est = PoseEstimator()

        # Load MPOSE2021-based activity classifier
        self.activity_clf = joblib.load("models/activity_mpose_knn.pkl")
        self.activity_classes = self.activity_clf.classes_

        # Per-person pose history (for actions & motion)
        # person_id -> deque of (J,3) pose frames
        #self.pose_buffers = defaultdict(lambda: deque(maxlen=30))

    def _get_person_id(self, det):
        """
        Placeholder person ID assignment.
        Later you can replace with a proper tracker (e.g. Deep SORT).
        """
        return id(det)

    def _update_activity(self, person_id, landmarks):
        """
        landmarks: (J,3) array for current frame (MediaPipe).
        Uses the last ~30 frames for this person to predict activity.
        """
        buf = self.pose_buffers[person_id]
        buf.append(landmarks)

        # Need enough history before predicting
        if len(buf) < 10:
            return "Unknown", 0.0

        # Shape: (T, J, 3)
        seq = np.stack(buf, axis=0)
        # Temporal pooling: mean over time -> (J,3) -> flatten to (1, J*3)
        feat = seq.mean(axis=0).reshape(1, -1)

        probs = self.activity_clf.predict_proba(feat)[0]
        idx = probs.argmax()
        return self.activity_classes[idx], float(probs[idx])

    def _estimate_motion(self, person_id):
        """
        Approximate motion level from the last two pose frames.
        """
        buf = self.pose_buffers[person_id]
        if len(buf) < 2:
            return "steady"

        arr = np.stack(buf, axis=0)  # (T, J, 3)
        # Average 2D displacement of joints between last two frames
        vel = np.linalg.norm(arr[-1, :, :2] - arr[-2, :, :2], axis=1).mean()

        if vel < 0.002:
            return "almost still"
        elif vel < 0.01:
            return "slow movement"
        else:
            return "fast movement"

    def _draw_person_info(self, frame, det, name, name_conf, activity, act_conf, movement):
        """
        Draw bounding box + identity + activity + movement on the frame.
        """
        x1, y1, x2, y2 = det["bbox"]
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

        # Text positions
        y_text = y1 - 40
        y1_line = max(20, y_text)
        y2_line = y1_line + 20
        y3_line = y2_line + 20

        cv2.putText(
            frame,
            f"Person: {name} ({name_conf:.2f})",
            (x1, y1_line),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
        )
        cv2.putText(
            frame,
            f"Activity: {activity} ({act_conf:.2f})",
            (x1, y2_line),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 0, 0),
            2,
        )
        cv2.putText(
            frame,
            f"Movement: {movement}",
            (x1, y3_line),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            2,
        )

    def process_frame(self, frame):
        """
        Run full pipeline on a single frame:
        - detect people
        - recognize faces
        - (pose/activity disabled for now)
        - draw annotations
        """
        detections = self.detector.detect(frame)
        face_results = self.face_rec.recognize_faces(frame)

        # Pose is disabled for now, so we force no landmarks
        landmarks = None

        for det in detections:
            pid = self._get_person_id(det)

            # WHO: match a face inside this person's bbox (simple heuristic)
            person_name, person_conf = "Unknown", 0.0
            for fr in face_results:
                top, right, bottom, left = fr["location"]
                fx1, fy1, fx2, fy2 = left, top, right, bottom
                px1, py1, px2, py2 = det["bbox"]
                if fx1 >= px1 and fy1 >= py1 and fx2 <= px2 and fy2 <= py2:
                    person_name, person_conf = fr["name"], fr["conf"]
                    break

            # WHAT + HOW: since pose is disabled, use placeholders
            activity = "Unknown"
            act_conf = 0.0
            movement = "unknown"

            # Draw everything
            self._draw_person_info(
                frame, det, person_name, person_conf, activity, act_conf, movement
            )

        return frame


    def run_webcam(self, source=0):
        """
        Run system on webcam.
        Press 'q' to quit.
        """
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            print("Cannot open camera")
            return

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            annotated = self.process_frame(frame)
            cv2.imshow("Human Recognition & Activity Understanding", annotated)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    system = HumanRecognitionSystem()
    system.run_webcam()
