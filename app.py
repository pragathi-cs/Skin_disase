from flask import Flask, render_template, request, redirect, url_for, session
import sqlite3
import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

app = Flask(__name__)
app.secret_key = "secretkey123"

# =====================
# MODEL CONFIG
# =====================
MODEL_PATH = "skin_disease_mobilenetv2.h5"
IMG_SIZE = 224
# Matches your training order exactly
CLASS_NAMES = ['measles', 'melanoma', 'psoriasis', 'ringworm']

# Ensure uploads folder exists so the app doesn't crash
UPLOAD_FOLDER = 'static/uploads'
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

model = load_model(MODEL_PATH)

# =====================
# DATABASE LOGIC
# =====================
def get_db():
    conn = sqlite3.connect("users.db")
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_db()
    # Updated User Table with Email
    conn.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE,
            password TEXT,
            email TEXT
        )
    """)
    # History Table (Keeping your teacher's suggestion!)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT,
            prediction TEXT,
            confidence REAL,
            date TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    conn.commit()
    conn.close()

init_db()
# =====================
# ROUTES
# =====================
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        username = request.form["username"]
        password = request.form["password"]
        try:
            conn = get_db()
            conn.execute("INSERT INTO users (username, password) VALUES (?,?)", (username, password))
            conn.commit()
            conn.close()
            return redirect(url_for("login"))
        except:
            return "Username already exists!"
    return render_template("register.html")

@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form["username"]
        password = request.form["password"]
        conn = get_db()
        user = conn.execute("SELECT * FROM users WHERE username=? AND password=?", (username, password)).fetchone()
        conn.close()
        if user:
            session["user"] = username
            return redirect(url_for("home"))
        return "Invalid Login"
    return render_template("login.html")

@app.route("/home")
def home():
    if "user" in session:
        conn = get_db()
        # Fetch history only for the logged-in user
        history = conn.execute("SELECT * FROM history WHERE username=? ORDER BY date DESC", (session["user"],)).fetchall()
        conn.close()
        return render_template("home.html", user=session["user"], history=history)
    return redirect(url_for("login"))

@app.route("/info-hub")
def info_hub():
    if "user" not in session:
        return redirect(url_for("login"))
    return render_template("info_hub.html")

@app.route("/dashboard")
def dashboard_redirect():
    return redirect(url_for('home'))

@app.route("/calendar")
def calendar():
    if "user" not in session:
        return redirect(url_for("login"))
    return render_template("calendar.html")

@app.route("/settings")
def settings():
    if "user" not in session:
        return redirect(url_for("login"))
    
    conn = get_db()
    user_data = conn.execute("SELECT * FROM users WHERE username = ?", (session["user"],)).fetchone()
    conn.close()
    return render_template("setting.html", user=user_data) # Note: 'setting' matches your filename
@app.route("/update_settings", methods=["POST"])
def update_settings():
    if "user" not in session:
        return redirect(url_for("login"))

    new_email = request.form.get("email")
    new_password = request.form.get("password")
    
    conn = get_db()
    if new_password: # If user typed a new password
        conn.execute("UPDATE users SET email = ?, password = ? WHERE username = ?", 
                     (new_email, new_password, session["user"]))
    else: # If they only changed the email
        conn.execute("UPDATE users SET email = ? WHERE username = ?", 
                     (new_email, session["user"]))
    
    conn.commit()
    conn.close()
    return redirect(url_for("profile"))
@app.route("/profile")
def profile():
    if "user" not in session:
        return redirect(url_for("login"))
    
    conn = get_db()
    user_data = conn.execute("SELECT * FROM users WHERE username = ?", (session["user"],)).fetchone()
    conn.close()
    
    return render_template("profile.html", user=user_data)

@app.route("/about")
def about():
    return render_template("about.html")
# =====================
# PREDICTION LOGIC
# =====================
@app.route("/predict", methods=["POST"])
def predict():
    if "user" not in session:
        return redirect(url_for("login"))

    file = request.files.get("file")
    if not file or file.filename == '':
        return "No file selected"

    # Save and Pre-process
    img_path = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(img_path)

    img = image.load_img(img_path, target_size=(IMG_SIZE, IMG_SIZE))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) / 255.0

    # AI Model Inference
    prediction = model.predict(img_array)
    conf_score = np.max(prediction)
    predicted_class = CLASS_NAMES[np.argmax(prediction)]

    # --- TEACHER'S REQUEST: Non-skin check ---
    # If confidence is too low, we assume it's not a skin disease image
    if conf_score < 0.45:  
        result_msg = "Invalid Image: Not recognized as skin-related."
        return render_template("result.html", prediction=result_msg, confidence=None, image_path=img_path)

    # --- SUCCESS: Save to History ---
    conn = get_db()
    conn.execute("INSERT INTO history (username, prediction, confidence) VALUES (?,?,?)",
                 (session["user"], predicted_class, round(float(conf_score * 100), 2)))
    conn.commit()
    conn.close()

    return render_template(
        "result.html",
        prediction=predicted_class.capitalize(),
        confidence=round(conf_score * 100, 2),
        image_path=img_path
    )

@app.route("/logout")
def logout():
    session.pop("user", None)
    return redirect(url_for("login"))

if __name__ == "__main__":
    app.run(debug=True)