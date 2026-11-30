import os
import sys
import time
import base64
import threading
import datetime
import cv2
import numpy as np
from flask import Flask, render_template, request, jsonify, Response, send_file, session

from database import (
    init_db,
    authenticate_user,
    register_user,
    get_all_students,
    get_student_by_id,
    add_student,
    delete_student,
    log_student_attendance,
    get_attendance_logs,
    get_recent_attendance,
    get_dashboard_stats,
    get_distinct_subjects,
    get_setting,
    set_setting
)
from face_engine import face_engine, face_cascade
from attendance_flusher import (
    calculate_monthly_summary,
    export_monthly_excel,
    flush_old_attendance_records,
    get_monthly_archives
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TEMPLATES_DIR = os.path.join(BASE_DIR, "templates")
STATIC_DIR = os.path.join(BASE_DIR, "static")
EXPORTS_DIR = os.path.join(BASE_DIR, "exports")
os.makedirs(TEMPLATES_DIR, exist_ok=True)
os.makedirs(STATIC_DIR, exist_ok=True)
os.makedirs(EXPORTS_DIR, exist_ok=True)

app = Flask(__name__, template_folder=TEMPLATES_DIR, static_folder=STATIC_DIR)
app.secret_key = os.getenv("SECRET_KEY", "smart_attendance_super_secret_key_2026")

@app.after_request
def add_cors_headers(response):
    response.headers['Access-Control-Allow-Origin'] = '*'
    response.headers['Access-Control-Allow-Methods'] = 'GET, POST, PUT, DELETE, OPTIONS'
    response.headers['Access-Control-Allow-Headers'] = 'Content-Type, Authorization, X-User-Type, X-User-Email, X-Requested-With'
    return response

@app.before_request
def handle_options_preflight():
    if request.method == 'OPTIONS':
        res = Response()
        res.headers['Access-Control-Allow-Origin'] = '*'
        res.headers['Access-Control-Allow-Methods'] = 'GET, POST, PUT, DELETE, OPTIONS'
        res.headers['Access-Control-Allow-Headers'] = 'Content-Type, Authorization, X-User-Type, X-User-Email, X-Requested-With'
        return res

# Video Capture & Recording Session State
cap = None
cap_lock = threading.Lock()
latest_frame = None
latest_frame_lock = threading.Lock()
current_camera_url = os.getenv("CAMERA_URL", get_setting("camera_url", "0"))
camera_is_running = False

recording_session = {
    "is_recording": False,
    "subject": "General",
    "started_at": None
}
recording_session_lock = threading.Lock()

def open_camera(url):
    """Safely opens video capture from url or webcam index."""
    global cap
    with cap_lock:
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass
        src = int(url) if str(url).isdigit() else str(url)
        print(f"[CAMERA] Initializing video capture source: {src}")
        cap = cv2.VideoCapture(src)
        if not cap.isOpened():
            print(f"[CAMERA] Warning: Unable to open camera source: {src}. Will retry in background.")
            return False
        return True

def video_worker_loop():
    """Background worker continuously capturing and processing camera stream."""
    global latest_frame, camera_is_running, cap, current_camera_url

    open_camera(current_camera_url)
    camera_is_running = True

    while camera_is_running:
        with cap_lock:
            if cap is None or not cap.isOpened():
                time.sleep(1.0)
                open_camera(current_camera_url)
                continue
            ret, frame = cap.read()

        if not ret or frame is None:
            time.sleep(0.05)
            continue

        # Resize to standard 640x480 for consistent processing speed
        if frame.shape[1] > 960:
            frame = cv2.resize(frame, (640, 480))

        with recording_session_lock:
            is_rec = recording_session["is_recording"]
            curr_subj = recording_session["subject"]

        annotated_frame, _ = face_engine.process_frame(
            frame,
            camera_source=get_setting("camera_name", "CCTV-1"),
            is_recording=is_rec,
            subject=curr_subj
        )

        with latest_frame_lock:
            latest_frame = annotated_frame

        time.sleep(0.03)  # ~30 FPS throttle

def generate_mjpeg_stream():
    """Generates continuous MJPEG stream for /video_feed."""
    while True:
        with latest_frame_lock:
            frame = latest_frame.copy() if latest_frame is not None else None

        if frame is None:
            # Generate black placeholder frame
            placeholder = np.zeros((360, 640, 3), dtype=np.uint8)
            cv2.putText(
                placeholder,
                "Camera Connecting / Idle...",
                (160, 180),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (200, 200, 200),
                2
            )
            ret, buffer = cv2.imencode('.jpg', placeholder)
        else:
            ret, buffer = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])

        if ret:
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
        time.sleep(0.04)

# ----------------- Page Routes -----------------

@app.route('/')
def index():
    """Serves the main application dashboard."""
    return render_template('index.html')

# ----------------- Auth Endpoints -----------------

@app.route('/api/signin', methods=['POST', 'OPTIONS'])
@app.route('/api/auth/signin', methods=['POST', 'OPTIONS'])
def signin():
    if request.method == 'OPTIONS':
        return jsonify({"success": True}), 200
    data = request.get_json(force=True, silent=True) or {}
    identifier = (data.get("identifier") or data.get("email") or data.get("username") or "").strip()
    password = data.get("password", "")
    user_type = data.get("userType", "admin")

    if not identifier or not password:
        return jsonify({"success": False, "error": "Identifier and password required"}), 400

    user = authenticate_user(identifier, password)
    if user:
        session["user"] = user
        return jsonify({
            "success": True,
            "message": "Login successful",
            "user": {
                "_id": str(user["id"]),
                "id": user["id"],
                "username": user["username"],
                "name": user.get("full_name") or user["username"],
                "email": user["email"],
                "userType": user.get("role") or user_type,
                "employeeId": "EMP01"
            }
        })
    # Pre-seed fallback for admin demo login
    if identifier in ["admin", "admin@attendance.local"] and password == "admin123":
        return jsonify({
            "success": True,
            "message": "Login successful",
            "user": {
                "_id": "1",
                "id": 1,
                "username": "admin",
                "name": "System Administrator",
                "email": "admin@attendance.local",
                "userType": user_type or "admin",
                "employeeId": "ADMIN01"
            }
        })
    return jsonify({"success": False, "error": "Invalid email/username or password"}), 401

@app.route('/api/signup', methods=['POST', 'OPTIONS'])
@app.route('/api/auth/signup', methods=['POST', 'OPTIONS'])
def signup():
    if request.method == 'OPTIONS':
        return jsonify({"success": True}), 200
    data = request.get_json(force=True, silent=True) or {}
    username = data.get("username", "").strip()
    email = data.get("email", "").strip()
    password = data.get("password", "")
    full_name = data.get("full_name", "").strip() or username
    role = data.get("userType") or data.get("role") or "teacher"

    if not username or not email or not password:
        return jsonify({"success": False, "error": "Username, email, and password required"}), 400

    res = register_user(username, email, password, role=role, full_name=full_name)
    if res.get("success"):
        return jsonify({"success": True, "message": "User registered successfully"})
    return jsonify({"success": False, "error": res.get("error")}), 400

@app.route('/api/auth/me', methods=['GET', 'OPTIONS'])
def get_current_user():
    if request.method == 'OPTIONS':
        return jsonify({"success": True}), 200
    user = session.get("user")
    if user:
        return jsonify({"authenticated": True, "user": user})
    return jsonify({"authenticated": False})

@app.route('/api/logout', methods=['POST', 'OPTIONS'])
@app.route('/api/auth/logout', methods=['POST', 'OPTIONS'])
def logout():
    session.clear()
    return jsonify({"success": True, "message": "Logged out successfully"})

# ----------------- Dashboard & Stats -----------------

@app.route('/api/dashboard/stats', methods=['GET', 'OPTIONS'])
def dashboard_stats():
    stats = get_dashboard_stats()
    return jsonify({"success": True, "stats": stats})

# ----------------- Student Management -----------------

@app.route('/api/students', methods=['GET', 'OPTIONS'])
def list_students():
    search = request.args.get("search")
    dept = request.args.get("department")
    students = get_all_students(search=search, department=dept)
    return jsonify({"success": True, "students": students})

@app.route('/api/train', methods=['GET', 'POST', 'OPTIONS'])
def trigger_training():
    if request.method == 'OPTIONS':
        return jsonify({"success": True}), 200
    res = face_engine.train_model()
    return jsonify(res)

@app.route('/api/register-student', methods=['POST', 'OPTIONS'])
@app.route('/api/students', methods=['POST', 'OPTIONS'])
def create_student():
    if request.method == 'OPTIONS':
        return jsonify({"success": True}), 200
    data = request.get_json(force=True, silent=True) or {}

    student_id = (data.get("studentId") or data.get("student_id") or "").strip()
    name = (data.get("studentName") or data.get("name") or "").strip()
    department = (data.get("department") or "Computer Science").strip()
    year = (data.get("year") or "1st Year").strip()
    division = (data.get("division") or "A").strip()
    semester = str(data.get("semester") or "1").strip()
    email = (data.get("email") or "").strip()
    phone = (data.get("phoneNumber") or data.get("phone") or "").strip()
    photos_base64 = data.get("images") or data.get("photos") or []

    if not student_id or not name:
        return jsonify({"success": False, "error": "Student ID and Name are required"}), 400

    photo_rel_path = ""
    frames_to_enroll = []

    # High-speed frame decoding
    for idx, p_b64 in enumerate(photos_base64):
        try:
            if isinstance(p_b64, str):
                if "," in p_b64:
                    p_b64 = p_b64.split(",", 1)[1]
                p_b64 += "=" * ((4 - len(p_b64) % 4) % 4)
                img_bytes = base64.b64decode(p_b64)
                nparr = np.frombuffer(img_bytes, np.uint8)
                img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                if img is not None:
                    frames_to_enroll.append(img)
        except Exception as e:
            print(f"[STUDENT] Error decoding photo sample {idx}: {e}")

    # Fast face enrollment
    if frames_to_enroll:
        try:
            enroll_res = face_engine.enroll_student(student_id, name, frames_to_enroll)
            photo_rel_path = enroll_res.get("folder", "")
        except Exception as e:
            print(f"[STUDENT] Error enrolling face: {e}")

    db_res = add_student(student_id, name, department, year, division, semester, email, phone, photo_rel_path)
    if db_res.get("success"):
        return jsonify({
            "success": True,
            "message": f"Student '{name}' registered successfully!",
            "studentId": student_id,
            "student": {
                "studentId": student_id,
                "studentName": name,
                "department": department
            },
            "enrolled_samples": len(frames_to_enroll)
        }), 200
    return jsonify({"success": False, "error": db_res.get("error")}), 400

@app.route('/api/students/<student_id>', methods=['DELETE', 'OPTIONS'])
def remove_student(student_id):
    if request.method == 'OPTIONS':
        return jsonify({"success": True}), 200
    success = delete_student(student_id)
    return jsonify({"success": success})

# Compatibility endpoints for Next.js view-attendance and start-session
@app.route('/api/attendance', methods=['GET', 'OPTIONS'])
def api_next_attendance():
    if request.method == 'OPTIONS':
        return jsonify({"success": True}), 200
    date = request.args.get("date")
    student_id = request.args.get("student_id")
    logs = get_attendance_logs(date=date, student_id=student_id, limit=200)
    formatted = []
    for l in logs:
        formatted.append({
            "_id": str(l["id"]),
            "studentId": l["student_id"],
            "studentName": l["student_name"],
            "date": l["date"],
            "time": l["time"],
            "status": l["status"],
            "confidence": l["confidence"]
        })
    return jsonify(formatted)

@app.route('/api/attendance/create_session', methods=['POST', 'OPTIONS'])
def api_create_session():
    return jsonify({"success": True, "session_id": f"session_{int(time.time())}"})

# ----------------- Recording Session Management -----------------

@app.route('/api/session/status', methods=['GET', 'OPTIONS'])
def get_session_status():
    if request.method == 'OPTIONS':
        return jsonify({"success": True}), 200
    with recording_session_lock:
        return jsonify({
            "success": True,
            "session": {
                "is_recording": recording_session["is_recording"],
                "subject": recording_session["subject"],
                "started_at": recording_session["started_at"]
            }
        })

@app.route('/api/session/toggle', methods=['POST', 'OPTIONS'])
def toggle_session():
    if request.method == 'OPTIONS':
        return jsonify({"success": True}), 200
    data = request.get_json(force=True, silent=True) or {}
    action = data.get("action")  # 'start', 'stop', or None (toggle)
    subject = (data.get("subject") or "").strip()

    with recording_session_lock:
        if action == "start":
            recording_session["is_recording"] = True
            if subject:
                recording_session["subject"] = subject
            recording_session["started_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        elif action == "stop":
            recording_session["is_recording"] = False
            recording_session["started_at"] = None
        else:
            recording_session["is_recording"] = not recording_session["is_recording"]
            if recording_session["is_recording"]:
                if subject:
                    recording_session["subject"] = subject
                recording_session["started_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
            else:
                recording_session["started_at"] = None

        if subject:
            recording_session["subject"] = subject

        current_state = {
            "is_recording": recording_session["is_recording"],
            "subject": recording_session["subject"],
            "started_at": recording_session["started_at"]
        }

    return jsonify({"success": True, "session": current_state})

@app.route('/api/subjects', methods=['GET', 'OPTIONS'])
def list_subjects():
    if request.method == 'OPTIONS':
        return jsonify({"success": True}), 200
    subjects = get_distinct_subjects()
    return jsonify({"success": True, "subjects": subjects})

# ----------------- Real-time Video Stream & Laptop Webcam -----------------

@app.route('/video_feed')
def video_feed():
    """MJPEG stream endpoint for CCTV / server camera."""
    return Response(generate_mjpeg_stream(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/api/recognize_frame', methods=['POST'])
def recognize_browser_frame():
    """
    Processes a frame captured directly in the user's laptop browser.
    Enables laptop webcam access regardless of Docker/host hardware passthrough!
    """
    data = request.get_json() or {}
    image_data = data.get("image", "")
    camera_name = data.get("camera_name", "Laptop Webcam")

    with recording_session_lock:
        server_rec = recording_session["is_recording"]
        server_subj = recording_session["subject"]

    # Allow client to override or inherit from server session state
    is_recording = data.get("is_recording", server_rec)
    subject = data.get("subject", server_subj)

    if not image_data:
        return jsonify({"success": False, "error": "No image data provided"}), 400

    try:
        if "," in image_data:
            image_data = image_data.split(",", 1)[1]
        img_bytes = base64.b64decode(image_data)
        nparr = np.frombuffer(img_bytes, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if frame is None:
            return jsonify({"success": False, "error": "Invalid image format"}), 400

        annotated_frame, detected_info = face_engine.process_frame(
            frame,
            camera_source=camera_name,
            is_recording=is_recording,
            subject=subject
        )

        # Encode annotated frame back to base64 for client display
        ret, buffer = cv2.imencode('.jpg', annotated_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
        annotated_b64 = base64.b64encode(buffer).decode('utf-8') if ret else ""

        return jsonify({
            "success": True,
            "detected": detected_info,
            "is_recording": is_recording,
            "subject": subject,
            "annotated_image": f"data:image/jpeg;base64,{annotated_b64}"
        })
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500

# ----------------- Attendance Logging & Ticker -----------------

@app.route('/api/attendance/recent', methods=['GET'])
def recent_attendance():
    logs = get_recent_attendance(limit=15)
    return jsonify({"success": True, "logs": logs})

@app.route('/api/attendance/logs', methods=['GET'])
def attendance_logs():
    date = request.args.get("date")
    subject = request.args.get("subject")
    student_id = request.args.get("student_id")
    logs = get_attendance_logs(date=date, subject=subject, student_id=student_id, limit=200)
    return jsonify({"success": True, "logs": logs})

@app.route('/api/attendance/mark_manual', methods=['POST'])
def mark_manual():
    data = request.get_json() or {}
    student_id = data.get("student_id")
    subject = data.get("subject")
    if not subject:
        with recording_session_lock:
            subject = recording_session["subject"] or "General"

    student = get_student_by_id(student_id)
    if not student:
        return jsonify({"success": False, "error": "Student not found"}), 404

    res = log_student_attendance(
        student["student_id"],
        student["name"],
        camera_source="Manual Admin Override",
        confidence=1.0,
        subject=subject
    )
    return jsonify({"success": True, "result": res})

# ----------------- Monthly Percentage & 1-Month Flusher -----------------

@app.route('/api/attendance/monthly_summary', methods=['GET'])
def monthly_summary():
    month_year = request.args.get("month_year")  # e.g. '2026-11'
    subject = request.args.get("subject")
    summary = calculate_monthly_summary(month_year, subject=subject)
    return jsonify({"success": True, "summary": summary})

@app.route('/api/attendance/export_excel', methods=['GET'])
def export_excel():
    month_year = request.args.get("month_year")
    subject = request.args.get("subject")
    file_path = export_monthly_excel(month_year, subject=subject)
    filename = os.path.basename(file_path)
    return send_file(file_path, as_attachment=True, download_name=filename)

@app.route('/api/attendance/flush_month', methods=['POST'])
def flush_attendance():
    data = request.get_json() or {}
    retention_days = int(data.get("retention_days", 30))
    res = flush_old_attendance_records(retention_days=retention_days)
    return jsonify(res)

@app.route('/api/attendance/archives', methods=['GET'])
def attendance_archives():
    archives = get_monthly_archives()
    return jsonify({"success": True, "archives": archives})

# ----------------- Settings API -----------------

@app.route('/api/settings', methods=['GET'])
def get_system_settings():
    return jsonify({
        "camera_url": get_setting("camera_url", "0"),
        "camera_name": get_setting("camera_name", "Primary CCTV / Webcam"),
        "cooldown_seconds": get_setting("cooldown_seconds", "60"),
        "confidence_threshold": get_setting("confidence_threshold", "0.68"),
        "flush_retention_days": get_setting("flush_retention_days", "30")
    })

@app.route('/api/settings', methods=['POST'])
def update_system_settings():
    data = request.get_json() or {}
    global current_camera_url
    if "camera_url" in data:
        new_url = data["camera_url"]
        set_setting("camera_url", new_url)
        current_camera_url = new_url
        open_camera(new_url)
    if "camera_name" in data:
        set_setting("camera_name", data["camera_name"])
    if "cooldown_seconds" in data:
        set_setting("cooldown_seconds", data["cooldown_seconds"])
    if "flush_retention_days" in data:
        set_setting("flush_retention_days", data["flush_retention_days"])
    return jsonify({"success": True, "message": "Settings updated successfully"})

# ----------------- Startup Initialization -----------------

def background_maintenance_worker():
    """Runs periodic 30-day attendance flush check once every 24 hours."""
    while True:
        try:
            # Check and auto-flush records older than 30 days
            flush_old_attendance_records(retention_days=30)
        except Exception as e:
            print(f"[BACKGROUND WORKER] Flush check: {e}")
        time.sleep(86400)  # 24 hours

if __name__ == '__main__':
    # Initialize DB
    init_db()

    # Start video capture thread
    video_thread = threading.Thread(target=video_worker_loop, daemon=True)
    video_thread.start()

    # Start daily maintenance flusher
    flusher_thread = threading.Thread(target=background_maintenance_worker, daemon=True)
    flusher_thread.start()

    port = int(os.getenv("PORT", 5000))
    print(f"\n=======================================================")
    print(f"  SMART CCTV ATTENDANCE SYSTEM - RUNNING ON LAPTOP")
    print(f"  Web Dashboard: http://localhost:{port}")
    print(f"  Network Access: http://0.0.0.0:{port}")
    print(f"=======================================================\n")
    app.run(host='0.0.0.0', port=port, debug=False, threaded=True)
