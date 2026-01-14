from pathlib import Path
import cv2
import numpy as np
import face_recognition
import pickle

class FaceRecognizer:
    def __init__(self, att_dir="data/att_faces", enc_path="models/face_encodings_att.pkl"):
        self.att_dir = Path(att_dir)
        self.enc_path = Path(enc_path)
        self.known_encodings = []
        self.known_labels = []
        self.tolerance = 0.5

    def encode_att_faces(self):
        for person_dir in sorted(self.att_dir.glob("s*")):
            label = person_dir.name   # "s1", "s2", ...
            for img_path in person_dir.glob("*.pgm"):
                img = face_recognition.load_image_file(str(img_path))
                encs = face_recognition.face_encodings(img)
                if encs:
                    self.known_encodings.append(encs[0])
                    self.known_labels.append(label)
        with open(self.enc_path, "wb") as f:
            pickle.dump({"encodings": self.known_encodings,
                         "labels": self.known_labels}, f)

    def load_or_create(self):
        if self.enc_path.exists():
            data = pickle.load(open(self.enc_path, "rb"))
            self.known_encodings = data["encodings"]
            self.known_labels = data["labels"]
        else:
            self.encode_att_faces()

    def recognize_faces(self, frame_bgr):
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        locs = face_recognition.face_locations(rgb, model="hog")
        encs = face_recognition.face_encodings(rgb, locs)

        results = []
        for loc, enc in zip(locs, encs):
            if self.known_encodings:
                dists = face_recognition.face_distance(self.known_encodings, enc)
                idx = np.argmin(dists)
                if dists[idx] < self.tolerance:
                    name = self.known_labels[idx]
                    conf = 1.0 - dists[idx]
                else:
                    name = "Unknown"
                    conf = 0.0
            else:
                name = "Unknown"
                conf = 0.0
            results.append({"location": loc, "name": name, "conf": conf})
        return results
