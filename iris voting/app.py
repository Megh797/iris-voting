from flask import Flask, render_template, request, redirect, url_for, flash, session, jsonify,Response
import mysql.connector
import os
import numpy as np
from werkzeug.utils import secure_filename
from datetime import datetime
from iris_scanner import scan_iris
import base64
import re
import cv2


app = Flask(__name__)
app.secret_key = "iris_secret"

# ----------------------------
# Fix for 413 Request Entity Too Large
# ----------------------------
app.config['MAX_CONTENT_LENGTH'] = 100 * 1024 * 1024  # 100 MB

def save_resized_image(image, path, max_size=600):
    h, w = image.shape[:2]
    scale = max_size / max(h, w)
    if scale < 1:
        image = cv2.resize(image, (int(w * scale), int(h * scale)))
    cv2.imwrite(path, image)


# ----------------------------
# Database connection
# ----------------------------
def get_db_connection():
    return mysql.connector.connect(
        host="localhost",
        user="root",
        password="",   # your MySQL root password (default is empty in XAMPP)
        database="voting_db",
        port=3306
    )

# ----------------------------
# Config
# ----------------------------
UPLOAD_FOLDER = "static/voters"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}
# ----------------------------
# Helpers
# ----------------------------
def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS

def compare_images(img1_path, img2_path):
    """Simple template matching for iris/face verification"""
    try:
        img1 = cv2.imread(img1_path, 0)
        img2 = cv2.imread(img2_path, 0)
        if img1 is None or img2 is None:
            return 0
        img1 = cv2.resize(img1, (400, 400))
        img2 = cv2.resize(img2, (400, 400))
        res = cv2.matchTemplate(img1, img2, cv2.TM_CCOEFF_NORMED)
        return float(res.max())
    except Exception as e:
        print("Error comparing images:", e)
        return 0.0
    
def capture_iris_image(user_id):
    cap = cv2.VideoCapture(0)
    iris_path = None

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Zoom into iris (crop center)
        h, w, _ = frame.shape
        cx, cy = w // 2, h // 2
        size = 100
        zoomed = frame[cy - size:cy + size, cx - size:cx + size]
        if zoomed.shape[0] > 0 and zoomed.shape[1] > 0:
            zoomed = cv2.resize(zoomed, (400, 400))

        cv2.imshow("Zoomed Iris - Press 'c' to Capture, 'q' to Quit", zoomed)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("c"):
            iris_filename = f"iris_{user_id}.png"
            iris_path = os.path.join(UPLOAD_FOLDER, iris_filename)
            cv2.imwrite(iris_path, zoomed)
            break
        elif key == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    return iris_path

# ----------------------------
# Iris scanner function
# ----------------------------
def scan_iris(upload_folder, iris_filename):
    import cv2, os

    cap = cv2.VideoCapture(0)
    iris_path = os.path.join(upload_folder, iris_filename)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Show live feed
        cv2.imshow("Iris Scanner - Press 's' to Save", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("s"):
            cv2.imwrite(iris_path, frame)
            print(f"Iris image saved at {iris_path}")
            break
        elif key == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    return iris_path

def scan_face(face_path):
    import cv2
    import numpy as np

    # Load uploaded face image
    uploaded_face = cv2.imread(face_path, cv2.IMREAD_GRAYSCALE)
    
    # Load registered faces from DB folder
    registered_folder = "static/registered_faces"
    for filename in os.listdir(registered_folder):
        registered_face = cv2.imread(os.path.join(registered_folder, filename), cv2.IMREAD_GRAYSCALE)
        if registered_face is None:
            continue
        # Resize to same shape if necessary
        uploaded_face_resized = cv2.resize(uploaded_face, (registered_face.shape[1], registered_face.shape[0]))
        # Compute similarity
        diff = cv2.absdiff(uploaded_face_resized, registered_face)
        score = np.sum(diff)
        if score < 1000000:  # tweak threshold based on your images
            return True
    return False

# ---------- ENTRY SCAN (IRIS VERIFICATION) ----------
@app.route('/entry', methods=['GET', 'POST'])
def entry():
    if request.method == 'POST':
        # Capture new iris image from webcam
        cam = cv2.VideoCapture(0)
        ret, frame = cam.read()
        if not ret:
            flash("Failed to capture iris image", "danger")
            return redirect(url_for('entry'))

        iris_path = os.path.join(app.config['UPLOAD_FOLDER'], "entry_iris.jpg")
        cv2.imwrite(iris_path, frame)
        cam.release()
        cv2.destroyAllWindows()

        # Get registered iris images from database
        conn = get_db_connection()
        cursor = conn.cursor(dictionary=True)
        cursor.execute("SELECT id, name, iris_image FROM voters")
        voters = cursor.fetchall()
        cursor.close()
        conn.close()

        best_match = None
        highest_score = -1.0

        for voter in voters:
            stored_path = voter['iris_image']
            if not stored_path or not os.path.exists(stored_path):
                continue
            score = compare_images(iris_path, stored_path)
            if score > highest_score:
                highest_score = score
                best_match = voter

        # Threshold (tune ~0.7 to 0.8)
        if best_match and highest_score >= 0.70:
            session['verified_voter_id'] = best_match['id']
            session['verified_voter_name'] = best_match.get('name')
            flash(f"Iris verified ✅ Voter ID: {best_match['id']}", "success")
            return redirect(url_for('vote'))
        else:
            flash("❌ Iris verification failed. Try again.", "danger")
            return redirect(url_for('entry'))

    return render_template('entry.html')

def capture_single_frame_from_webcam(save_to_path):
    """Opens webcam, grabs one frame, saves it, returns True/False."""
    cap = cv2.VideoCapture(0)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        return False
    os.makedirs(os.path.dirname(save_to_path), exist_ok=True)
    cv2.imwrite(save_to_path, frame)
    # Close any OpenCV windows if they pop
    try:
        cv2.destroyAllWindows()
    except:
        pass
    return True

# Example route to capture iris
@app.route("/capture_iris")
def capture_iris():
    frame = scan_iris()   # ✅ call the function
    if frame is not None:
        cv2.imwrite("static/uploads/iris_capture.jpg", frame)
        flash("Iris captured successfully!", "success")
    else:
        flash("Failed to capture iris", "danger")
    return redirect(url_for("home"))
# ----------------------------
# Routes
# ----------------------------
@app.route("/")
def home():
    # Homepage with Get Started → directly goes to verify
    return render_template("index.html", title="Home", start_voting_url=url_for("start_voting"))

@app.route("/start_voting")
def start_voting():
    # clear previous session before starting new verification
    session.pop("verified_voter_id", None)
    session.pop("verified_voter_name", None)
    return redirect(url_for("verify"))

# ----------------------------
# About Page
# ----------------------------
@app.route("/about")
def about():
    return render_template("about.html")

# -------------------
# Webcam capture route
# -------------------
camera = cv2.VideoCapture(0)

def gen_iris():
    while True:
        ret, frame = camera.read()
        if not ret:
            continue
        
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Load face detector
        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            # Zoom in to eye region (assuming iris roughly in upper half of face)
            eye_region = frame[y:y+h//2, x:x+w]
            # Optional: detect eyes inside this region for more precise iris
            eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')
            eyes = eye_cascade.detectMultiScale(cv2.cvtColor(eye_region, cv2.COLOR_BGR2GRAY))
            for (ex, ey, ew, eh) in eyes:
                iris = eye_region[ey:ey+eh, ex:ex+ew]  # cropped iris area
                iris = cv2.resize(iris, (200,200))  # zoomed size
                # Draw rectangle for visualization
                cv2.rectangle(frame, (x+ex, y+ey), (x+ex+ew, y+ey+eh), (0,255,0), 2)
        
        ret, jpeg = cv2.imencode('.jpg', frame)
        frame_bytes = jpeg.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n\r\n')

@app.route('/iris_feed')
def iris_feed():
    return Response(gen_iris(), mimetype='multipart/x-mixed-replace; boundary=frame')

# ----------------------------
# Registration Page
# ----------------------------

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        name = request.form['name']
        aadhar = request.form['aadhar']
        face_data = request.form['face_image']
        iris_data = request.form['iris_image']

        # -----------------------
        # Save face image
        # -----------------------
        face_filename = f"{secure_filename(name)}_face.jpg"
        face_path = os.path.join(UPLOAD_FOLDER, face_filename)
        if face_data:
            with open(face_path, "wb") as f:
                f.write(base64.b64decode(face_data.split(',')[1]))

        # -----------------------
        # Save iris image
        # -----------------------
        iris_filename = f"{secure_filename(name)}_iris.jpg"
        iris_path = os.path.join(UPLOAD_FOLDER, iris_filename)
        if iris_data:
            with open(iris_path, "wb") as f:
                f.write(base64.b64decode(iris_data.split(',')[1]))

        # -----------------------
        # Save into DB
        # -----------------------
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute(
            "INSERT INTO voters (name, aadhar, face_image, iris_image) VALUES (%s,%s,%s,%s)",
            (name, aadhar, face_filename, iris_filename)
        )
        conn.commit()
        conn.close()

        # -----------------------
        # Store static voter reference (for verification later)
        # -----------------------
        static_voter_dir = os.path.join("static", "voters", secure_filename(name))
        os.makedirs(static_voter_dir, exist_ok=True)

        # Copy images to static voter folder
        import shutil
        shutil.copy(face_path, os.path.join(static_voter_dir, face_filename))
        shutil.copy(iris_path, os.path.join(static_voter_dir, iris_filename))

        flash("✅ Voter registered successfully! Face & Iris saved for recognition.", "success")
        return redirect(url_for('register'))

    return render_template("register.html")

# ----------------------------
# Verification (Iris Scan via Webcam)
# ----------------------------
# Simple template matching for iris/face verification
def compare_with_registered(frame):
    # Convert frame to grayscale
    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    for voter_file in os.listdir(UPLOAD_FOLDER):
        voter_path = os.path.join(UPLOAD_FOLDER, voter_file)
        voter_img = cv2.imread(voter_path, cv2.IMREAD_GRAYSCALE)
    
        if voter_img is None:
            continue
    
        # Resize to match input frame size
        voter_resized = cv2.resize(voter_img, (gray_frame.shape[1], gray_frame.shape[0]))

        # Template matching
        result = cv2.matchTemplate(gray_frame, voter_resized, cv2.TM_CCOEFF_NORMED)
        _, score, _, _ = cv2.minMaxLoc(result)

        if score > 0.7:  # threshold for matching
            return True, voter_file.split(".")[0]  # return voter name/id

    return False, None

# ----------------------------
# Verify Route (Webcam-based)
# ----------------------------
@app.route("/verify", methods=["GET", "POST"])
def verify():
    voter_id = session.get("voter_id", None)
    voter_name = session.get("voter_name", "unknown")

    if request.method == "POST":
        iris_image = request.form.get("iris_image")
        face_image = request.form.get("face_image")
        candidate_id = request.form.get("candidate_id")

        if not voter_id:
            flash("❌ Voter session expired. Please login again.", "danger")
            return redirect(url_for("home"))

        # Check if voter already voted
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM votes WHERE voter_id = %s", (voter_id,))
        already_voted = cursor.fetchone()
        if already_voted:
            flash("⚠️ You have already voted.", "warning")
            cursor.close()
            conn.close()
            return redirect(url_for("results"))

        # Ensure all biometrics and candidate are provided
        if iris_image and face_image and candidate_id:
            os.makedirs("scans", exist_ok=True)
            iris_path = f"scans/iris_{voter_name}.png"
            face_path = f"scans/face_{voter_name}.png"

            with open(iris_path, "wb") as f:
                f.write(base64.b64decode(iris_image.split(",")[1]))
            with open(face_path, "wb") as f:
                f.write(base64.b64decode(face_image.split(",")[1]))

            # Record the vote
            cursor.execute(
                "INSERT INTO votes (voter_id, candidate_id) VALUES (%s, %s)",
                (voter_id, candidate_id)
            )
            conn.commit()
            cursor.close()
            conn.close()

            # Mark voter as verified & voted
            session['verified'] = True
            flash("✅ Vote submitted successfully!", "success")
            return redirect(url_for("results"))

        flash("❌ Please scan iris, face, and select candidate.", "danger")
        cursor.close()
        conn.close()
        return redirect(url_for("verify"))

    # GET → Load candidates for voting
    conn = get_db_connection()
    cursor = conn.cursor(dictionary=True)
    cursor.execute("SELECT id, name, party FROM candidates")
    candidates = cursor.fetchall()
    cursor.close()
    conn.close()

    return render_template("verify.html", candidates=candidates)

def get_voter_id():
    # Example: match uploaded iris to voter DB
    conn = get_db_connection()
    cursor = conn.cursor(dictionary=True)
    cursor.execute("SELECT id, iris_image FROM voters")
    voters = cursor.fetchall()
    
    for voter in voters:
        # Use your existing scan_iris to compare with DB iris
        if scan_iris(voter['iris_image']):  
            return voter['id']
    return None

@app.route("/verify_live_iris", methods=["GET", "POST"])
def verify_live_iris():
    if request.method == "POST":
        # Capture one frame from webcam
        cap = cv2.VideoCapture(0)
        ret, frame = cap.read()
        cap.release()
        if not ret:
            flash("Failed to capture iris. Try again.", "danger")
            return redirect(url_for("verify_live_iris"))

        # Scan iris using updated function
        iris_img = scan_iris(frame)
        if iris_img is None:
            flash("❌ Could not detect iris. Try again.", "danger")
            return redirect(url_for("verify_live_iris"))

        # Save temporarily
        captured_path = os.path.join(UPLOAD_FOLDER, "verify_live_iris.png")
        cv2.imwrite(captured_path, iris_img)

        # Compare with registered voters
        conn = get_db_connection()
        cursor = conn.cursor(dictionary=True)
        cursor.execute("SELECT id, name, iris_image FROM voters")
        voters = cursor.fetchall()
        cursor.close()
        conn.close()

        best_score = 0.0
        best_voter = None
        threshold = 0.70

        for voter in voters:
            iris_path = voter.get("iris_image")
            if not iris_path or not os.path.exists(iris_path):
                continue
            score = compare_images(captured_path, iris_path)
            if score > best_score:
                best_score = score
                best_voter = voter

        if best_voter and best_score >= threshold:
            session["verified_voter_id"] = best_voter["id"]
            session["verified_voter_name"] = best_voter.get("name")
            flash(f"✅ Iris verified: {best_voter.get('name', best_voter['id'])} (score {best_score:.2f})", "success")
            return redirect(url_for("vote"))
        else:
            flash("❌ Verification failed. No matching iris found.", "danger")
            return redirect(url_for("verify_live_iris"))

    # GET
    return render_template("verify_live_iris.html")

# ----------------------------
# Vote route
# ----------------------------
@app.route("/vote", methods=["GET", "POST"])
def vote():
    if "voter_id" not in session:
        flash("Please verify before voting.", "danger")
        return redirect(url_for("verify"))

    conn = get_db_connection()
    cursor = conn.cursor(dictionary=True)

    # Fetch candidates with vote counts
    cursor.execute("""
        SELECT c.id, c.name, c.party, COUNT(v.id) AS votes 
        FROM candidates c
        LEFT JOIN votes v ON c.id = v.candidate_id
        GROUP BY c.id, c.name, c.party
    """)
    candidates = cursor.fetchall()

    if request.method == "POST":
        candidate_id = request.form["candidate_id"]
        voter_id = session["voter_id"]

        # ✅ Check if the voter has already voted
        cursor.execute("SELECT * FROM votes WHERE voter_id=%s", (voter_id,))
        existing_vote = cursor.fetchone()

        if existing_vote:
            flash("You have already voted!", "warning")
        else:
            try:
                cursor.execute(
                    "INSERT INTO votes (voter_id, candidate_id) VALUES (%s, %s)",
                    (voter_id, candidate_id)
                )
                conn.commit()
                flash("✅ Vote cast successfully!", "success")
                session.pop("voter_id", None)  # remove session only after success
                return redirect(url_for("verify"))
            except mysql.connector.Error as e:
                flash(f"Database error: {str(e)}", "danger")

    cursor.close()
    conn.close()
    return render_template("vote.html", candidates=candidates)

# ----------------------------
# Thank You page
# ----------------------------
@app.route("/thank_you")
def thank_you():
    return render_template("thank_you.html")

# ----------------------------
# Admin Dashboard
# ----------------------------
@app.route("/admin")
def admin():
    conn = get_db_connection()
    cursor = conn.cursor(dictionary=True)

    cursor.execute("SELECT COUNT(*) AS total FROM voters")
    total_voters = cursor.fetchone()["total"]

    cursor.execute("SELECT COUNT(*) AS total FROM candidates")
    total_candidates = cursor.fetchone()["total"]

    cursor.close()
    conn.close()

    return render_template(
        "admin.html",
        total_voters=total_voters,
        total_candidates=total_candidates
    )

# Admin page to view, add, and delete registrations
@app.route('/admin/registrations', methods=['GET', 'POST'])
def manage_registrations():
    conn = get_db_connection()
    cursor = conn.cursor(dictionary=True)
    
    # Handle deletion
    if request.method == 'POST' and 'delete_id' in request.form:
        del_id = request.form['delete_id']
        cursor.execute("DELETE FROM voters WHERE id=%s", (del_id,))
        conn.commit()
        flash("✅ Registration deleted successfully.", "success")
    
    # Handle manual addition (optional: just name + aadhar)
    if request.method == 'POST' and 'add_name' in request.form:
        name = request.form['add_name']
        aadhar = request.form['add_aadhar']
        # If you want, can skip face/iris for manual addition or keep placeholders
        cursor.execute("INSERT INTO voters (name, aadhar, face_image, iris_image) VALUES (%s,%s,%s,%s)",
                       (name, aadhar, '', ''))
        conn.commit()
        flash("✅ Registration added successfully.", "success")
    
    cursor.execute("SELECT * FROM voters ORDER BY id DESC")
    voters = cursor.fetchall()
    conn.close()
    return render_template('admin_registrations.html', voters=voters)

# ------------------ Candidates Page ------------------
@app.route("/candidates", methods=["GET", "POST"])
def candidates():
    conn = get_db_connection()
    cursor = conn.cursor(dictionary=True)

    if request.method == "POST":
        # ✅ Case 1: Adding a candidate
        if "name" in request.form and "party" in request.form:
            name = request.form.get("name").strip()
            party = request.form.get("party").strip()

            if not name or not party:
                flash("Name and Party are required!", "danger")
                return redirect(url_for("candidates"))

            # Prevent duplicate candidate entries
            cursor.execute(
                "SELECT * FROM candidates WHERE name=%s AND party=%s",
                (name, party),
            )
            existing = cursor.fetchone()

            if existing:
                flash("Candidate already exists!", "warning")
            else:
                cursor.execute(
                    "INSERT INTO candidates (name, party) VALUES (%s, %s)",
                    (name, party),
                )
                conn.commit()
                flash("Candidate added successfully!", "success")

        # ✅ Case 2: Voting for a candidate
        elif "candidate_id" in request.form:
            candidate_id = request.form.get("candidate_id")
            voter_id = session.get("voter_id")  # must be set after verify

            if not voter_id:
                flash("You must verify before voting.", "danger")
                return redirect(url_for("verify"))

            # Check if already voted
            cursor.execute("SELECT * FROM votes WHERE voter_id=%s", (voter_id,))
            existing_vote = cursor.fetchone()

            if existing_vote:
                flash("You have already voted!", "warning")
            else:
                cursor.execute(
                    "INSERT INTO votes (voter_id, candidate_id) VALUES (%s, %s)",
                    (voter_id, candidate_id),
                )
                conn.commit()
                flash("Your vote has been recorded successfully!", "success")

    # Fetch all candidates
    cursor.execute("SELECT * FROM candidates")
    candidates = cursor.fetchall()

    # For stats
    cursor.execute("SELECT COUNT(*) AS total FROM candidates")
    total_candidates = cursor.fetchone()["total"]

    cursor.execute("SELECT COUNT(*) AS total FROM voters")
    total_voters = cursor.fetchone()["total"]

    cursor.close()
    conn.close()

    return render_template(
        "candidates.html",
        candidates=candidates,
        total_candidates=total_candidates,
        total_voters=total_voters,
    )


@app.route("/delete_candidate/<int:id>", methods=["POST"])
def delete_candidate(id):
    conn = get_db_connection()
    cursor = conn.cursor()

    # Also delete votes associated with the candidate
    cursor.execute("DELETE FROM votes WHERE candidate_id = %s", (id,))
    cursor.execute("DELETE FROM candidates WHERE id = %s", (id,))
    conn.commit()

    cursor.close()
    conn.close()

    flash("Candidate and related votes deleted successfully!", "danger")
    return redirect(url_for("candidates"))

# ----------------------------
# Results Page
# ----------------------------
@app.route("/results")
def results():
    conn = get_db_connection()
    cursor = conn.cursor(dictionary=True)
    cursor.execute("""
        SELECT c.name, COUNT(v.id) as total_votes 
        FROM candidates c 
        LEFT JOIN votes v ON c.id = v.candidate_id 
        GROUP BY c.id
    """)
    results = cursor.fetchall()
    cursor.close()
    conn.close()
    return render_template("result.html", results=results)

@app.route("/entry_scan", methods=["GET", "POST"])
def entry_scan():
    if request.method == "POST":
        # Capture a fresh frame from webcam
        cap = cv2.VideoCapture(0)
        ret, frame = cap.read()
        cap.release()
        if not ret:
            flash("Failed to capture iris. Try again.", "danger")
            return redirect(url_for("entry_scan"))

        # Use updated scan_iris
        iris_img = scan_iris(frame)
        if iris_img is None:
            flash("❌ Could not detect iris. Try again.", "danger")
            return redirect(url_for("entry_scan"))

        # Save iris image temporarily
        captured_path = os.path.join(UPLOAD_FOLDER, "entry_scan_iris.png")
        cv2.imwrite(captured_path, iris_img)

        # Compare with voters in DB
        conn = get_db_connection()
        cursor = conn.cursor(dictionary=True)
        cursor.execute("SELECT id, name, iris_image FROM voters")
        voters = cursor.fetchall()
        cursor.close()
        conn.close()

        best_score = 0.0
        best_voter = None
        threshold = 0.70

        for voter in voters:
            iris_path = voter.get("iris_image")
            if not iris_path or not os.path.exists(iris_path):
                continue
            score = compare_images(captured_path, iris_path)
            if score > best_score:
                best_score = score
                best_voter = voter

        if best_voter and best_score >= threshold:
            session["verified_voter_id"] = best_voter["id"]
            session["verified_voter_name"] = best_voter.get("name")
            flash(f"✅ Iris verified: {best_voter.get('name', best_voter['id'])} (score {best_score:.2f})", "success")
            return redirect(url_for("vote"))
        else:
            flash("❌ Verification failed. No matching iris found.", "danger")
            return redirect(url_for("entry_scan"))

    # GET
    return render_template("entry_scan.html")

# ----------------------------
# Run
# ----------------------------
if __name__ == "__main__":
    if not os.path.exists(UPLOAD_FOLDER):
        os.makedirs(UPLOAD_FOLDER)
    app.run(debug=True)
