import os
import sqlite3
import datetime
from werkzeug.security import generate_password_hash, check_password_hash

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
os.makedirs(DATA_DIR, exist_ok=True)
DB_PATH = os.getenv("DB_PATH", os.path.join(DATA_DIR, "smart_attendance.db"))

def get_connection():
    """Returns a SQLite connection with row factory enabled."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    """Initializes tables and seeds default admin account."""
    conn = get_connection()
    cursor = conn.cursor()

    cursor.executescript("""
    CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT UNIQUE NOT NULL,
        email TEXT UNIQUE NOT NULL,
        password_hash TEXT NOT NULL,
        role TEXT DEFAULT 'admin',
        full_name TEXT,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );

    CREATE TABLE IF NOT EXISTS students (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        student_id TEXT UNIQUE NOT NULL,
        name TEXT NOT NULL,
        department TEXT DEFAULT 'Computer Science',
        year TEXT DEFAULT '1st Year',
        division TEXT DEFAULT 'A',
        email TEXT,
        phone TEXT,
        photo_path TEXT,
        is_active INTEGER DEFAULT 1,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );

    CREATE TABLE IF NOT EXISTS attendance (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        student_id TEXT NOT NULL,
        student_name TEXT NOT NULL,
        subject TEXT DEFAULT 'General',
        date TEXT NOT NULL,
        time TEXT NOT NULL,
        timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        camera_source TEXT DEFAULT 'CCTV-1',
        confidence REAL DEFAULT 1.0,
        status TEXT DEFAULT 'present'
    );

    CREATE TABLE IF NOT EXISTS monthly_reports (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        student_id TEXT NOT NULL,
        student_name TEXT NOT NULL,
        subject TEXT DEFAULT 'General',
        department TEXT,
        month_year TEXT NOT NULL,
        total_days INTEGER NOT NULL,
        present_days INTEGER NOT NULL,
        absent_days INTEGER NOT NULL,
        attendance_percentage REAL NOT NULL,
        status_label TEXT,
        flushed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );

    CREATE TABLE IF NOT EXISTS settings (
        key TEXT PRIMARY KEY,
        value TEXT
    );
    """)

    try:
        cursor.execute("ALTER TABLE students ADD COLUMN semester TEXT DEFAULT '1'")
        conn.commit()
    except Exception:
        pass

    try:
        cursor.execute("ALTER TABLE attendance ADD COLUMN subject TEXT DEFAULT 'General'")
        conn.commit()
    except Exception:
        pass

    try:
        cursor.execute("ALTER TABLE monthly_reports ADD COLUMN subject TEXT DEFAULT 'General'")
        conn.commit()
    except Exception:
        pass

    cursor.execute("SELECT id FROM users WHERE username = ?", ("admin",))
    if not cursor.fetchone():
        admin_pass = generate_password_hash("admin123")
        cursor.execute(
            "INSERT INTO users (username, email, password_hash, role, full_name) VALUES (?, ?, ?, ?, ?)",
            ("admin", "admin@attendance.local", admin_pass, "admin", "System Administrator")
        )
        print("[DATABASE] Created default administrator: admin / admin123")

    # Set default settings if not exists
    default_settings = [
        ("camera_url", "0"),
        ("camera_name", "Primary CCTV / Webcam"),
        ("cooldown_seconds", "60"),
        ("confidence_threshold", "0.68"),
        ("flush_retention_days", "30"),
        ("auto_flush_enabled", "true")
    ]
    for k, v in default_settings:
        cursor.execute("INSERT OR IGNORE INTO settings (key, value) VALUES (?, ?)", (k, v))

    conn.commit()
    conn.close()
    print(f"[DATABASE] Initialized SQLite at: {DB_PATH}")

# ----------------- User Authentication -----------------

def authenticate_user(identifier, password):
    """Authenticates by username or email."""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute(
        "SELECT * FROM users WHERE username = ? OR email = ?",
        (identifier.strip(), identifier.strip())
    )
    user = cursor.fetchone()
    conn.close()

    if user and check_password_hash(user["password_hash"], password):
        return {
            "id": user["id"],
            "username": user["username"],
            "email": user["email"],
            "role": user["role"],
            "full_name": user["full_name"]
        }
    return None

def register_user(username, email, password, role="teacher", full_name=""):
    """Registers a new user."""
    conn = get_connection()
    cursor = conn.cursor()
    try:
        pw_hash = generate_password_hash(password)
        cursor.execute(
            "INSERT INTO users (username, email, password_hash, role, full_name) VALUES (?, ?, ?, ?, ?)",
            (username.strip(), email.strip().lower(), pw_hash, role, full_name.strip())
        )
        conn.commit()
        user_id = cursor.lastrowid
        conn.close()
        return {"success": True, "id": user_id}
    except sqlite3.IntegrityError:
        conn.close()
        return {"success": False, "error": "Username or email already exists."}

# ----------------- Student Management -----------------

def get_all_students(search=None, department=None):
    """Returns list of students with optional search and department filter."""
    conn = get_connection()
    cursor = conn.cursor()
    query = "SELECT * FROM students WHERE is_active = 1"
    params = []

    if search:
        query += " AND (name LIKE ? OR student_id LIKE ?)"
        s = f"%{search}%"
        params.extend([s, s])

    if department and department != "All":
        query += " AND department = ?"
        params.append(department)

    query += " ORDER BY name ASC"
    cursor.execute(query, params)
    students = [dict(row) for row in cursor.fetchall()]
    conn.close()
    return students

def get_student_by_id(student_id):
    """Retrieves student by student_id or internal id."""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM students WHERE student_id = ? OR id = ?", (str(student_id), str(student_id)))
    row = cursor.fetchone()
    conn.close()
    return dict(row) if row else None

def add_student(student_id, name, department="Computer Science", year="1st Year", division="A", semester="1", email="", phone="", photo_path=""):
    """Adds or updates a student."""
    conn = get_connection()
    cursor = conn.cursor()
    try:
        cursor.execute("""
            INSERT INTO students (student_id, name, department, year, division, semester, email, phone, photo_path, is_active)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 1)
            ON CONFLICT(student_id) DO UPDATE SET
                name=excluded.name,
                department=excluded.department,
                year=excluded.year,
                division=excluded.division,
                semester=excluded.semester,
                email=excluded.email,
                phone=excluded.phone,
                photo_path=COALESCE(excluded.photo_path, students.photo_path),
                is_active=1
        """, (student_id.strip(), name.strip(), department.strip(), year.strip(), division.strip(), str(semester).strip(), email.strip(), phone.strip(), photo_path))
        conn.commit()
        last_id = cursor.lastrowid
        conn.close()
        return {"success": True, "id": last_id, "student_id": student_id}
    except Exception as e:
        conn.close()
        return {"success": False, "error": str(e)}

def delete_student(student_id):
    """Soft deletes or deactivates a student."""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("UPDATE students SET is_active = 0 WHERE student_id = ?", (student_id,))
    conn.commit()
    conn.close()
    return True

# ----------------- Attendance Logging -----------------

def log_student_attendance(student_id, student_name, camera_source="CCTV-1", confidence=1.0, subject="General"):
    """Logs attendance for student if cooldown has elapsed today for this subject."""
    conn = get_connection()
    cursor = conn.cursor()

    now = datetime.datetime.now()
    today_str = now.strftime("%Y-%m-%d")
    time_str = now.strftime("%H:%M:%S")
    sub = (subject or "General").strip()

    # Cooldown check: has this student been marked for this subject in the last 60 seconds?
    cursor.execute("""
        SELECT timestamp FROM attendance
        WHERE student_id = ? AND date = ? AND subject = ?
        ORDER BY id DESC LIMIT 1
    """, (student_id, today_str, sub))
    last_row = cursor.fetchone()

    if last_row:
        try:
            last_ts = datetime.datetime.strptime(last_row["timestamp"], "%Y-%m-%d %H:%M:%S")
            if (now - last_ts).total_seconds() < 60:
                conn.close()
                return {"logged": False, "reason": "cooldown"}
        except Exception:
            pass

    cursor.execute("""
        INSERT INTO attendance (student_id, student_name, subject, date, time, timestamp, camera_source, confidence, status)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'present')
    """, (student_id, student_name, sub, today_str, time_str, now.strftime("%Y-%m-%d %H:%M:%S"), camera_source, float(confidence)))
    conn.commit()
    conn.close()
    return {"logged": True, "student_name": student_name, "subject": sub, "time": time_str, "date": today_str}

def get_attendance_logs(date=None, start_date=None, end_date=None, student_id=None, subject=None, limit=200):
    """Retrieves detailed attendance logs with date and subject filtering."""
    conn = get_connection()
    cursor = conn.cursor()
    query = "SELECT * FROM attendance WHERE 1=1"
    params = []

    if date:
        query += " AND date = ?"
        params.append(date)
    if subject and subject != "All":
        query += " AND subject = ?"
        params.append(subject)
    if start_date:
        query += " AND date >= ?"
        params.append(start_date)
    if end_date:
        query += " AND date <= ?"
        params.append(end_date)
    if student_id:
        query += " AND student_id = ?"
        params.append(student_id)

    query += " ORDER BY id DESC LIMIT ?"
    params.append(limit)

    cursor.execute(query, params)
    logs = [dict(row) for row in cursor.fetchall()]
    conn.close()
    return logs

def get_distinct_subjects():
    """Returns list of distinct subjects recorded in the database."""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT DISTINCT subject FROM attendance WHERE subject IS NOT NULL AND subject != '' ORDER BY subject ASC")
    rows = cursor.fetchall()
    conn.close()
    subjects = [r["subject"] for r in rows] if rows else []
    default_subjects = ["General", "Computer Networks", "Operating Systems", "Machine Learning", "Database Systems", "Software Engineering"]
    for s in default_subjects:
        if s not in subjects:
            subjects.append(s)
    return sorted(subjects)

def get_recent_attendance(limit=12):
    """Gets the most recent attendance logs for the dashboard live feed."""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        SELECT a.*, s.department, s.photo_path
        FROM attendance a
        LEFT JOIN students s ON a.student_id = s.student_id
        ORDER BY a.id DESC LIMIT ?
    """, (limit,))
    logs = [dict(row) for row in cursor.fetchall()]
    conn.close()
    return logs

def get_dashboard_stats():
    """Computes stats for the main dashboard."""
    conn = get_connection()
    cursor = conn.cursor()

    today_str = datetime.datetime.now().strftime("%Y-%m-%d")

    cursor.execute("SELECT COUNT(*) as cnt FROM students WHERE is_active = 1")
    total_students = cursor.fetchone()["cnt"]

    cursor.execute("SELECT COUNT(DISTINCT student_id) as cnt FROM attendance WHERE date = ?", (today_str,))
    present_today = cursor.fetchone()["cnt"]

    absent_today = max(0, total_students - present_today)
    attendance_rate = round((present_today / total_students * 100), 1) if total_students > 0 else 0.0

    # Total historical logs count
    cursor.execute("SELECT COUNT(*) as cnt FROM attendance")
    total_records = cursor.fetchone()["cnt"]

    # Oldest record date to show days until 1-month flush
    cursor.execute("SELECT MIN(date) as oldest FROM attendance")
    oldest_date = cursor.fetchone()["oldest"]

    conn.close()
    return {
        "total_students": total_students,
        "present_today": present_today,
        "absent_today": absent_today,
        "attendance_rate": attendance_rate,
        "total_records": total_records,
        "oldest_record_date": oldest_date or today_str
    }

# ----------------- Settings -----------------

def get_setting(key, default=""):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT value FROM settings WHERE key = ?", (key,))
    row = cursor.fetchone()
    conn.close()
    return row["value"] if row else default

def set_setting(key, value):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("INSERT OR REPLACE INTO settings (key, value) VALUES (?, ?)", (key, str(value)))
    conn.commit()
    conn.close()
