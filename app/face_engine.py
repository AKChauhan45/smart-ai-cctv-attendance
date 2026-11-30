import os
import sys
import time
import json
import threading
import cv2
import numpy as np

if hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
        sys.stderr.reconfigure(encoding='utf-8')
    except Exception:
        pass

from database import log_student_attendance, get_all_students

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, "dataset")
TRAINER_PATH = os.path.join(BASE_DIR, "trainer.yml")
LABEL_MAP_PATH = os.path.join(BASE_DIR, "label_map.json")
os.makedirs(DATASET_PATH, exist_ok=True)

# Haar cascade classifier for face detection
cascade_candidates = [
    os.path.join(BASE_DIR, 'haarcascade_frontalface_default.xml'),
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml',
    os.path.expanduser(r'~/.deepface/weights/haarcascade_frontalface_default.xml')
]
face_cascade = None
for p in cascade_candidates:
    if os.path.exists(p):
        fc = cv2.CascadeClassifier(p)
        if not fc.empty():
            face_cascade = fc
            break

# DeepFace availability check
try:
    from deepface import DeepFace
    DEEPFACE_AVAILABLE = True
except ImportError:
    DEEPFACE_AVAILABLE = False

class FaceEngine:
    def __init__(self):
        self.is_recognizing = False
        self.recognized_faces = []
        self.worker_lock = threading.Lock()
        self.train_lock = threading.Lock()
        self.label_map = {}  # {str(numeric_label): {"student_id": str, "name": str}}
        self.is_model_trained = False
        self.total_enrolled_images = 0

        # Initialize LBPH face recognizer
        try:
            self.recognizer = cv2.face.LBPHFaceRecognizer_create(radius=1, neighbors=8, grid_x=8, grid_y=8)
        except AttributeError:
            self.recognizer = None
            print("[WARN] cv2.face module not available; please install opencv-contrib-python.")

        # Load existing trained model and label map if available
        self.load_model()

    def load_model(self):
        """Loads saved LBPH model and label map from disk."""
        if os.path.exists(LABEL_MAP_PATH):
            try:
                with open(LABEL_MAP_PATH, "r", encoding="utf-8") as f:
                    self.label_map = json.load(f)
            except Exception as e:
                print(f"[FACE ENGINE] Failed to load label map: {e}")
                self.label_map = {}

        if self.recognizer and os.path.exists(TRAINER_PATH) and len(self.label_map) > 0:
            try:
                self.recognizer.read(TRAINER_PATH)
                self.is_model_trained = True
                print(f"[FACE ENGINE] Loaded trained model with {len(self.label_map)} registered identity(ies).")
                return True
            except Exception as e:
                print(f"[FACE ENGINE] Failed to read trainer.yml: {e}")
                self.is_model_trained = False

        # If model not loaded but dataset exists, auto-train immediately
        return self.train_model()

    def train_model(self):
        """
        Scans dataset/, extracts all face images, assigns integer labels,
        and trains the LBPH recognizer. Saves trainer.yml and label_map.json.
        """
        if not self.recognizer:
            return {"success": False, "error": "OpenCV face recognizer unavailable."}

        with self.train_lock:
            faces = []
            labels = []
            new_label_map = {}
            current_id = 1
            total_images = 0

            # Scan dataset directory
            for folder_name in sorted(os.listdir(DATASET_PATH)):
                folder_path = os.path.join(DATASET_PATH, folder_name)
                if not os.path.isdir(folder_path):
                    continue

                # Parse folder name: <student_id>_<name> or <name>
                if "_" in folder_name:
                    sid, sname = folder_name.split("_", 1)
                    sname = sname.replace("_", " ")
                else:
                    sid = folder_name
                    sname = folder_name

                assigned_label = current_id
                current_id += 1
                new_label_map[str(assigned_label)] = {
                    "student_id": sid,
                    "name": sname,
                    "folder": folder_name
                }

                # Load student face images
                student_img_count = 0
                for fname in os.listdir(folder_path):
                    if not fname.lower().endswith((".jpg", ".jpeg", ".png")):
                        continue
                    img_path = os.path.join(folder_path, fname)
                    try:
                        img = cv2.imread(img_path)
                        if img is None:
                            continue
                        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                        # Detect face ROI consistently
                        detected_faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=3, minSize=(30, 30)) if face_cascade else []
                        if len(detected_faces) > 0:
                            fx, fy, fw, fh = max(detected_faces, key=lambda f: f[2] * f[3])
                            roi = gray[fy:fy+fh, fx:fx+fw]
                        else:
                            roi = gray
                        resized = cv2.resize(roi, (160, 160))
                        faces.append(resized)
                        labels.append(assigned_label)
                        student_img_count += 1
                        total_images += 1
                    except Exception as err:
                        print(f"[TRAINER] Error loading image {img_path}: {err}")

            if len(faces) == 0:
                self.is_model_trained = False
                self.total_enrolled_images = 0
                return {"success": False, "message": "No face images found in dataset to train."}

            try:
                print(f"\n[TRAINER] Training face recognition model on {len(faces)} images across {len(new_label_map)} student(s)...")
                self.recognizer.train(faces, np.array(labels, dtype=np.int32))
                self.recognizer.save(TRAINER_PATH)

                self.label_map = new_label_map
                with open(LABEL_MAP_PATH, "w", encoding="utf-8") as f:
                    json.dump(new_label_map, f, indent=2)

                self.is_model_trained = True
                self.total_enrolled_images = total_images
                print(f"[TRAINER] [SUCCESS] Model trained and saved to: {TRAINER_PATH}")
                print(f"[TRAINER] Active identities: {[v['name'] for v in self.label_map.values()]}\n")

                return {
                    "success": True,
                    "students_count": len(self.label_map),
                    "total_images": total_images,
                    "identities": [v["name"] for v in self.label_map.values()]
                }
            except Exception as e:
                print(f"[TRAINER ERROR] Failed to train model: {e}")
                self.is_model_trained = False
                return {"success": False, "error": str(e)}

    def enroll_student(self, student_id, student_name, image_or_frames):
        """
        Enrolls student face by saving sample images into dataset/<student_id>_<student_name>/
        and immediately trains the model!
        """
        folder_name = f"{student_id}_{student_name.replace(' ', '_')}"
        save_dir = os.path.join(DATASET_PATH, folder_name)
        os.makedirs(save_dir, exist_ok=True)

        frames = image_or_frames if isinstance(image_or_frames, list) else [image_or_frames]
        saved_count = 0

        for idx, frame in enumerate(frames):
            if frame is None:
                continue
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=3, minSize=(40, 40)) if face_cascade else []

            if len(faces) > 0:
                largest = max(faces, key=lambda f: f[2] * f[3])
                x, y, w, h = largest
                mx, my = int(w * 0.15), int(h * 0.15)
                x1, y1 = max(0, x - mx), max(0, y - my)
                x2, y2 = min(frame.shape[1], x + w + mx), min(frame.shape[0], y + h + my)
                crop = frame[y1:y2, x1:x2]
            else:
                crop = frame

            # Resize standard 160x160
            crop_resized = cv2.resize(crop, (160, 160))
            file_path = os.path.join(save_dir, f"sample_{idx}_{int(time.time()*1000)}.jpg")
            if cv2.imwrite(file_path, crop_resized):
                saved_count += 1

        # Delete any DeepFace pickle caches
        for f in os.listdir(DATASET_PATH):
            if f.startswith("representations_") and f.endswith(".pkl"):
                try:
                    os.remove(os.path.join(DATASET_PATH, f))
                except Exception:
                    pass

        # Train the model immediately with new images
        train_res = self.train_model()

        return {
            "saved_samples": saved_count,
            "folder": save_dir,
            "trained": train_res.get("success", False)
        }

    def process_frame(self, frame, camera_source="CCTV-1", is_recording=True, subject="General"):
        """
        Processes camera frame with Haar Cascade face detection and LBPH recognition.
        If is_recording is True, logs attendance with the specified subject.
        If is_recording is False, runs in preview/standby mode without marking attendance.
        """
        if frame is None:
            return None, []

        annotated = frame.copy()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        faces = []
        if face_cascade:
            faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(50, 50))

        detected_info = []

        # Header status overlay
        if is_recording:
            status_text = f"REC ACTIVE | Subj: {subject} | Faces: {len(faces)}"
            status_color = (0, 0, 255)  # Red recording badge
        else:
            status_text = f"STANDBY (RECORDING PAUSED) | Faces: {len(faces)}"
            status_color = (180, 180, 180)

        cv2.rectangle(annotated, (10, 8), (len(status_text) * 11 + 20, 36), (20, 20, 20), -1)
        cv2.putText(
            annotated,
            status_text,
            (16, 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            status_color,
            2
        )

        for (x, y, w, h) in faces:
            label_text = "Unknown"
            color = (0, 0, 240)  # Red for unknown
            student_id = None
            student_name = "Unknown"
            confidence_pct = 0
            is_match = False

            if self.is_model_trained and self.recognizer and len(self.label_map) > 0:
                face_roi = gray[y:y+h, x:x+w]
                try:
                    resized_roi = cv2.resize(face_roi, (160, 160))
                    pred_label, distance = self.recognizer.predict(resized_roi)

                    # In LBPH: distance is dissimilarity (0 is exact match, < 75 is match)
                    if distance < 75.0 and str(pred_label) in self.label_map:
                        student_info = self.label_map[str(pred_label)]
                        student_id = student_info["student_id"]
                        student_name = student_info["name"]
                        is_match = True

                        confidence_pct = max(50, min(100, int(100 - (distance / 75.0) * 50)))

                        if is_recording:
                            label_text = f"{student_name} ({confidence_pct}%) - {subject}"
                            color = (34, 197, 94)  # Green when recording

                            # Automatically record attendance with active subject
                            log_student_attendance(
                                student_id=student_id,
                                student_name=student_name,
                                camera_source=camera_source,
                                confidence=round(confidence_pct / 100.0, 2),
                                subject=subject
                            )
                        else:
                            label_text = f"{student_name} (Standby - Not Logged)"
                            color = (234, 179, 8)  # Yellow when standby
                    else:
                        label_text = f"Unknown ({int(distance)})"
                except Exception:
                    pass

            # Draw stylish box
            cv2.rectangle(annotated, (x, y), (x + w, y + h), color, 2)

            # Draw background banner for label text
            (tw, th), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 2)
            banner_top = max(0, y - th - 8)
            cv2.rectangle(annotated, (x, banner_top), (x + tw + 10, y), color, -1)
            cv2.putText(annotated, label_text, (x + 5, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 2)

            detected_info.append({
                "box": [int(x), int(y), int(w), int(h)],
                "label": label_text,
                "student_id": student_id,
                "student_name": student_name,
                "confidence": confidence_pct,
                "is_recognized": is_match,
                "is_recorded": is_match and is_recording,
                "subject": subject
            })

        return annotated, detected_info

# Global face engine instance
face_engine = FaceEngine()
