import cv2
import numpy as np
import mediapipe as mp


class PoseEstimator:
    """
    Pose estimator using MediaPipe's classic solutions.pose API.

    Returns landmarks as (J,3): x, y, z (normalized coordinates).
    """

    def __init__(self):
        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(
            static_image_mode=False,
            model_complexity=0,
            smooth_landmarks=True,
            enable_segmentation=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

    def estimate(self, frame_bgr):
        """
        Estimate pose landmarks for a BGR frame.

        Returns:
            dict with:
              - 'landmarks': np.ndarray (J,3)
              - 'visibility': np.ndarray (J,)
            or None if no person is detected.
        """
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        result = self.pose.process(rgb)

        if not result.pose_landmarks:
            return None

        lms = result.pose_landmarks.landmark
        xs = [lm.x for lm in lms]
        ys = [lm.y for lm in lms]
        zs = [lm.z for lm in lms]
        vis = [lm.visibility for lm in lms]

        landmarks = np.stack([xs, ys, zs], axis=1)  # (J,3)
        visibility = np.array(vis, dtype=np.float32)

        return {"landmarks": landmarks, "visibility": visibility}
