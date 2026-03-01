import pickle
import os
import cv2
import numpy as np
import face_recognition
import pandas as pd
from datetime import datetime
from scipy.spatial import distance as dist

# -------------------- Liveness Detection --------------------
def eye_aspect_ratio(eye):
    """Calculate the eye aspect ratio for blink detection."""
    A = dist.euclidean(eye[1], eye[5])
    B = dist.euclidean(eye[2], eye[4])
    C = dist.euclidean(eye[0], eye[3])
    return (A + B) / (2.0 * C)

def detect_liveness(image):
    """
    Returns a liveness score between 0 and 1.
    1 = real person, 0 = fake/spoof.
    """
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    face_landmarks_list = face_recognition.face_landmarks(rgb)
    if not face_landmarks_list:
        return 0.0
    landmarks = face_landmarks_list[0]
    left_eye = landmarks['left_eye']
    right_eye = landmarks['right_eye']
    left_ear = eye_aspect_ratio(left_eye)
    right_ear = eye_aspect_ratio(right_eye)
    ear = (left_ear + right_ear) / 2.0
    eye_score = min(ear / 0.25, 1.0) if ear < 0.25 else 1.0

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    texture_score = min(laplacian_var / 100.0, 1.0) if laplacian_var < 100 else 1.0

    return (eye_score * 0.5 + texture_score * 0.5)

# -------------------- Face Recognition Core --------------------
class FaceRecognitionCore:
    def __init__(self):
        self.known_face_encodings = []
        self.known_face_names = []
        self.known_face_ids = []
        self.known_face_data = []
        self.tolerance = 0.5          # Lower = stricter matching
        self.liveness_threshold = 0.6  # Minimum liveness score for valid face
        self.detection_model = 'hog'   # 'hog' is faster, 'cnn' is more accurate
        self.upsample_times = 1         # Increase to detect smaller faces
        self.load_data()

    # -------------------- Data Persistence --------------------
    def load_data(self):
        try:
            if os.path.exists('registered_faces.pkl'):
                with open('registered_faces.pkl', 'rb') as f:
                    data = pickle.load(f)
                    self.known_face_encodings = data.get('encodings', [])
                    self.known_face_names = data.get('names', [])
                    self.known_face_ids = data.get('ids', [])
                    self.known_face_data = data.get('data', [])
                print(f"[INFO] Loaded {len(self.known_face_encodings)} faces")
        except Exception as e:
            print(f"[ERROR] Load error: {e}")

    def save_data(self):
        data = {
            'encodings': self.known_face_encodings,
            'names': self.known_face_names,
            'ids': self.known_face_ids,
            'data': self.known_face_data
        }
        with open('registered_faces.pkl', 'wb') as f:
            pickle.dump(data, f)
        print(f"[INFO] Saved {len(self.known_face_encodings)} faces")

    # -------------------- Registration --------------------
    def register_face(self, image, name, user_id, department=""):
        """
        Register a new face.
        Returns (success, message).
        """
        # Liveness check
        liveness = detect_liveness(image)
        if liveness < self.liveness_threshold:
            return False, f"Liveness check failed (score: {liveness:.2f})"

        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        # Detect faces (try multiple upsampling levels)
        locs = face_recognition.face_locations(rgb, number_of_times_to_upsample=self.upsample_times, model=self.detection_model)
        if len(locs) == 0:
            locs = face_recognition.face_locations(rgb, number_of_times_to_upsample=self.upsample_times+1, model=self.detection_model)
        if len(locs) == 0:
            return False, "No face detected. Please ensure good lighting and face is clearly visible."
        if len(locs) > 1:
            return False, "Multiple faces detected. Only one person at a time."

        encs = face_recognition.face_encodings(rgb, locs)
        if not encs:
            return False, "Could not encode face. Please try again."
        encoding = encs[0]

        # Check for duplicate (too close to existing face)
        if self.known_face_encodings:
            dists = face_recognition.face_distance(self.known_face_encodings, encoding)
            if min(dists) < 0.4:
                best = np.argmin(dists)
                return False, f"Already registered as {self.known_face_names[best]}"

        # Save
        self.known_face_encodings.append(encoding)
        self.known_face_names.append(name)
        self.known_face_ids.append(user_id)
        self.known_face_data.append({
            'id': user_id,
            'name': name,
            'department': department,
            'registered_on': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        })
        self.save_data()
        return True, f"Registered {name} (liveness: {liveness:.2f})"

    # -------------------- Live Video Processing --------------------
    def process_frame(self, frame):
        """
        Process a single video frame:
        - Detect faces
        - Recognize known faces
        - Draw bounding boxes with names
        Returns (annotated_frame, list_of_recognized_ids)
        """
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        locs = face_recognition.face_locations(rgb, number_of_times_to_upsample=self.upsample_times, model=self.detection_model)
        encs = face_recognition.face_encodings(rgb, locs)

        recognized_ids = []
        for (top, right, bottom, left), enc in zip(locs, encs):
            # Compare with known faces
            if self.known_face_encodings:
                matches = face_recognition.compare_faces(self.known_face_encodings, enc, tolerance=self.tolerance)
                if True in matches:
                    matched_idx = matches.index(True)
                    name = self.known_face_names[matched_idx]
                    user_id = self.known_face_ids[matched_idx]
                    recognized_ids.append(user_id)
                    color = (0, 255, 0)  # Green for recognized
                else:
                    name = "Unknown"
                    user_id = None
                    color = (0, 0, 255)  # Red for unknown
            else:
                name = "Unknown"
                user_id = None
                color = (0, 0, 255)

            # Draw bounding box and label
            cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
            cv2.putText(frame, name, (left, top-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        return frame, recognized_ids

    # -------------------- Attendance Marking (for button) --------------------
    def mark_attendance_for_ids(self, user_ids):
        """
        Mark attendance for a list of user IDs (if not already marked today).
        Returns list of (user_id, name) that were newly marked.
        """
        marked = []
        today = datetime.now().strftime("%Y%m%d")
        filename = f"attendance_{today}.csv"

        for uid in user_ids:
            if not self._already_marked(uid, filename):
                idx = self.known_face_ids.index(uid)
                name = self.known_face_names[idx]
                self._save_attendance(uid, name, filename)
                marked.append((uid, name))
                print(f"[INFO] Marked attendance for {name}")
        return marked

    def _already_marked(self, user_id, filename):
        """Check if user already has attendance marked today."""
        if not os.path.exists(filename):
            return False
        try:
            df = pd.read_csv(filename)
            return user_id in df['ID'].values
        except:
            return False

    def _save_attendance(self, user_id, name, filename):
        """Save a single attendance record to CSV."""
        import csv
        now = datetime.now()
        file_exists = os.path.exists(filename)
        with open(filename, 'a', newline='') as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow(['ID', 'Name', 'Date', 'Time'])
            writer.writerow([user_id, name, now.strftime("%Y-%m-%d"), now.strftime("%H:%M:%S")])

    # -------------------- Utility --------------------
    def get_stats(self):
        return {'total_users': len(self.known_face_encodings)}