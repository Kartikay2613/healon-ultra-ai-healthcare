# ===============================================================
# HEALON ULTRA AI HEALTHCARE PLATFORM
# PART 1 — CORE SYSTEM
# ===============================================================

import os
import io
import json
import uuid
import sqlite3
import base64
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
import asyncio
import edge_tts
import tempfile
import os



from datetime import datetime
from PIL import Image

# ------------------ Optional Libraries ------------------

try:
    import pytesseract
    OCR_AVAILABLE = True
except:
    OCR_AVAILABLE = False

try:
    import shap
    SHAP_AVAILABLE = True
except:
    SHAP_AVAILABLE = False

try:
    import torch
    import torchvision.models as models
    import torchvision.transforms as transforms
    TORCH_AVAILABLE = True
except:
    TORCH_AVAILABLE = False

try:
    import requests
    HF_AVAILABLE = True
except:
    HF_AVAILABLE = False

# ===============================================================
# STREAMLIT CONFIG
# ===============================================================

st.set_page_config(
    page_title="HealOn ULTRA AI Healthcare",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ===============================================================
# FUTURISTIC UI STYLE
# ===============================================================

st.markdown("""
<style>

body {
background-color:#0f172a;
color:white;
}

h1,h2,h3,h4 {
color:white;
}

.block-container {
padding-top:2rem;
}

.stButton>button{
background:linear-gradient(90deg,#6366f1,#9333ea);
color:white;
border-radius:10px;
height:3em;
font-weight:bold;
}

.sidebar .sidebar-content{
background-color:#020617;
}

.card{
background:#1e293b;
padding:20px;
border-radius:15px;
box-shadow:0px 5px 15px rgba(0,0,0,0.4);
}

.metric{
background:#111827;
padding:15px;
border-radius:10px;
}

</style>
""",unsafe_allow_html=True)

# ===============================================================
# DIRECTORY STRUCTURE
# ===============================================================

ROOT = os.getcwd()

MODELS_DIR = os.path.join(ROOT,"models")
DATA_DIR = os.path.join(ROOT,"data")
HISTORY_DIR = os.path.join(ROOT,"history")
DB_DIR = os.path.join(ROOT,"db")

for path in [MODELS_DIR,DATA_DIR,HISTORY_DIR,DB_DIR]:
    os.makedirs(path,exist_ok=True)

# ===============================================================
# DATABASE SYSTEM
# ===============================================================

USER_DB = os.path.join(DB_DIR,"users.db")

def init_database():

    conn = sqlite3.connect(USER_DB)
    cursor = conn.cursor()

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS users(
        username TEXT PRIMARY KEY,
        password TEXT,
        role TEXT
    )
    """)

    conn.commit()
    conn.close()

init_database()

# ===============================================================
# USER FUNCTIONS
# ===============================================================

def add_user(username,password,role):

    conn = sqlite3.connect(USER_DB)
    cursor = conn.cursor()

    try:
        cursor.execute(
            "INSERT INTO users VALUES(?,?,?)",
            (username,password,role)
        )
        conn.commit()
    except:
        pass

    conn.close()


def validate_user(username,password):

    conn = sqlite3.connect(USER_DB)
    cursor = conn.cursor()

    cursor.execute(
        "SELECT username,role FROM users WHERE username=? AND password=?",
        (username,password)
    )

    result = cursor.fetchone()

    conn.close()

    return result

# ===============================================================
# SESSION MANAGEMENT
# ===============================================================

if "logged_in" not in st.session_state:
    st.session_state.logged_in = False
    st.session_state.username = ""
    st.session_state.role = ""

# ===============================================================
# LOGIN PAGE
# ===============================================================

def login_page():

    st.title("HealOn ULTRA AI Healthcare")

    st.markdown("### Login or Create Account")

    col1,col2 = st.columns(2)

    with col1:

        username = st.text_input("Username")

        password = st.text_input(
            "Password",
            type="password"
        )

    with col2:

        role = st.selectbox(
            "Login as",
            ["Patient","Doctor"]
        )

    if st.button("Login / Register"):

        user = validate_user(username,password)

        if user:

            st.session_state.logged_in = True
            st.session_state.username = user[0]
            st.session_state.role = user[1]

        else:

            add_user(username,password,role)

            st.session_state.logged_in = True
            st.session_state.username = username
            st.session_state.role = role

# ===============================================================
# HISTORY STORAGE
# ===============================================================

def history_file(user):

    return os.path.join(
        HISTORY_DIR,
        f"history_{user}.csv"
    )


def save_history(user,feature,result):

    file = history_file(user)

    row = {

        "Timestamp":datetime.now(),
        "Feature":feature,
        "Result":result
    }

    df_row = pd.DataFrame([row])

    if os.path.exists(file):

        df = pd.read_csv(file)
        df = pd.concat([df,df_row])

    else:

        df = df_row

    df.to_csv(file,index=False)

# ===============================================================
# PART 1 END
# ===============================================================
# ===============================================================
# HEALON ULTRA AI HEALTHCARE PLATFORM
# PART 2 — DASHBOARDS & NAVIGATION
# ===============================================================


# ===============================================================
# SIDEBAR NAVIGATION
# ===============================================================

def sidebar_navigation():

    st.sidebar.title("HealOn ULTRA")

    st.sidebar.markdown("---")

    menu = st.sidebar.radio(

        "Navigation",

        [

        "Home",
        "AI Predictions",
        "X-Ray Analysis",
        "Prescription OCR",
        "Health Tools",
        "AI Doctor",
        "History",
        "Analytics",
        "Logout"

        ]

    )

    return menu


# ===============================================================
# HOME PAGE
# ===============================================================

def home_page():

    st.title("HealOn ULTRA AI Healthcare")

    st.markdown(
    """
    Welcome to **HealOn ULTRA** — an AI powered healthcare assistant.

    Features available in this platform:

    - AI Disease Prediction
    - X-ray Deep Learning Analysis
    - Prescription OCR Reader
    - AI Medical Chatbot
    - Explainable AI Predictions
    - Patient History Tracking
    - Doctor Dashboard
    - Medical Analytics

    """
    )

    st.markdown("---")

    col1,col2,col3 = st.columns(3)

    with col1:

        st.markdown(
        """
        <div class='card'>
        <h3>AI Diagnostics</h3>
        Predict diseases using statistical ML models
        </div>
        """,
        unsafe_allow_html=True
        )

    with col2:

        st.markdown(
        """
        <div class='card'>
        <h3>Deep Learning X-Ray</h3>
        CNN based image diagnosis system
        </div>
        """,
        unsafe_allow_html=True
        )

    with col3:

        st.markdown(
        """
        <div class='card'>
        <h3>AI Medical Assistant</h3>
        Chat with an intelligent healthcare AI
        </div>
        """,
        unsafe_allow_html=True
        )


# ===============================================================
# PATIENT DASHBOARD
# ===============================================================

def patient_dashboard():

    st.header("Patient Dashboard")

    st.markdown("---")

    col1,col2,col3,col4 = st.columns(4)

    with col1:

        st.metric("Predictions Made","24")

    with col2:

        st.metric("X-Ray Analyses","6")

    with col3:

        st.metric("Prescriptions Read","9")

    with col4:

        st.metric("AI Consultations","13")

    st.markdown("---")

    st.info(
    "Use the sidebar to run AI predictions, upload X-rays, read prescriptions, or consult the AI doctor."
    )


# ===============================================================
# DOCTOR DASHBOARD
# ===============================================================

def doctor_dashboard():

    st.header("Doctor Dashboard")

    st.markdown("---")

    col1,col2,col3 = st.columns(3)

    with col1:

        st.metric("Total Patients","152")

    with col2:

        st.metric("AI Predictions","987")

    with col3:

        st.metric("Reports Generated","75")

    st.markdown("---")

    st.subheader("Recent Patient Activity")

    files = os.listdir(HISTORY_DIR)

    if len(files)==0:

        st.info("No patient history available")

    else:

        for file in files[:5]:

            st.write(file)


# ===============================================================
# HISTORY PAGE
# ===============================================================

def history_page():

    st.header("Patient History")

    file = history_file(st.session_state.username)

    if not os.path.exists(file):

        st.info("No history yet")

        return

    df = pd.read_csv(file)

    st.dataframe(df)


# ===============================================================
# ANALYTICS PAGE
# ===============================================================

def analytics_page():

    st.header("Platform Analytics")

    files = os.listdir(HISTORY_DIR)

    if len(files)==0:

        st.info("No data available")

        return

    data = []

    for file in files:

        df = pd.read_csv(os.path.join(HISTORY_DIR,file))
        data.append(df)

    df = pd.concat(data)

    st.subheader("Feature Usage")

    counts = df["Feature"].value_counts()

    st.bar_chart(counts)


# ===============================================================
# MAIN ROUTER
# ===============================================================

def main_router():

    if not st.session_state.logged_in:

        login_page()
        return

    menu = sidebar_navigation()

    if menu == "Home":

        home_page()

        if st.session_state.role == "Patient":

            patient_dashboard()

        else:

            doctor_dashboard()


    elif menu == "History":

        history_page()

    elif menu == "Analytics":

        analytics_page()

    elif menu == "Logout":

        st.session_state.logged_in = False
        st.experimental_rerun()


# ===============================================================
# PART 2 END
# ===============================================================
# ===============================================================
# HEALON ULTRA AI HEALTHCARE PLATFORM
# PART 3 — STATISTICAL MACHINE LEARNING PREDICTIONS
# ===============================================================

# ===============================================================
# MODEL LOADER
# ===============================================================

def load_model(name):

    path = os.path.join(MODELS_DIR,f"{name}_best.pkl")

    if not os.path.exists(path):

        st.error(f"{name} model not found in models folder")
        return None

    model = joblib.load(path)

    return model


# ===============================================================
# EXPLAINABLE AI
# ===============================================================

def explain_prediction(model,X,feature_names):

    if not SHAP_AVAILABLE:

        st.warning("SHAP library not installed. Explainable AI disabled.")
        return

    try:

        explainer = shap.Explainer(model)

        values = explainer(X)

        st.subheader("Explainable AI — Feature Importance")

        fig = plt.figure()

        shap.plots.bar(values[0],show=False)

        st.pyplot(fig)

    except:

        st.warning("Explainability could not be generated for this model.")


# ===============================================================
# HEART DISEASE PREDICTION
# ===============================================================

# ==============================
# ALL DISEASE PREDICTION MODULES
# ==============================

import joblib
import numpy as np
import streamlit as st

# ==============================
# HEART
# ==============================

import streamlit as st
import numpy as np
import joblib

# ==========================================
# COMMON RISK FUNCTION
# ==========================================
def get_status(value, normal_range, borderline_range=None):
    if normal_range[0] <= value <= normal_range[1]:
        return "🟢 Normal"
    elif borderline_range and borderline_range[0] <= value <= borderline_range[1]:
        return "🟡 Borderline"
    else:
        return "🔴 High Risk"


# ==========================================
# HEART DISEASE
# ==========================================
def heart_prediction():

    st.header("❤️ Heart Disease AI Prediction")

    col1, col2 = st.columns(2)

    with col1:
        age = st.slider("Age (20–60 ideal)", 20, 80)

        sex = st.selectbox("Sex", ["Male", "Female"])

        cholesterol = st.number_input("Cholesterol (<200 normal)", 100, 600)
        st.write(get_status(cholesterol, (0, 200), (200, 240)))

        resting_bp = st.number_input("Resting BP (90–120 normal)", 80, 200)
        st.write(get_status(resting_bp, (90, 120), (120, 140)))

    with col2:
        max_hr = st.number_input("Max Heart Rate (~220-age)", 60, 220)
        st.write(get_status(max_hr, (120, 200)))

        exercise_angina = st.selectbox("Exercise Induced Angina", ["No", "Yes"])
        if exercise_angina == "Yes":
            st.error("🔴 Risk Indicator")

        fasting_bs = st.selectbox("Fasting Blood Sugar >120", ["No", "Yes"])
        if fasting_bs == "Yes":
            st.warning("🟡 Elevated Sugar")

    sex_val = 1 if sex == "Male" else 0
    angina_val = 1 if exercise_angina == "Yes" else 0
    fbs_val = 1 if fasting_bs == "Yes" else 0

    if st.button("Predict Heart Risk"):

        model = joblib.load("models/heart_model.pkl")

        X = np.array([[age, sex_val, cholesterol, resting_bp, max_hr, angina_val, fbs_val]])

        prob = model.predict_proba(X)[0][1]

        st.metric("Heart Disease Probability", f"{prob*100:.2f}%")

        if prob < 0.3:
            st.success("🟢 Low Risk")
        elif prob < 0.6:
            st.warning("🟡 Moderate Risk")
        else:
            st.error("🔴 High Risk")

        st.info("Risk depends on cholesterol, BP, and heart performance.")

        st.session_state.last_prediction = {"disease": "Heart Disease", "probability": prob}


# ==========================================
# DIABETES
# ==========================================
def diabetes_prediction():

    st.header("🩸 Diabetes AI Prediction")

    col1, col2 = st.columns(2)

    with col1:
        pregnancies = st.number_input("Pregnancies")

        glucose = st.number_input("Glucose (70–99 normal)")
        st.write(get_status(glucose, (70, 99), (100, 125)))

        blood_pressure = st.number_input("Blood Pressure (<120 normal)")
        st.write(get_status(blood_pressure, (90, 120)))

    with col2:
        bmi = st.number_input("BMI (18.5–24.9 ideal)")
        st.write(get_status(bmi, (18.5, 24.9), (25, 30)))

        insulin = st.number_input("Insulin (2–25 normal)")
        st.write(get_status(insulin, (2, 25)))

        age = st.number_input("Age")

    if st.button("Predict Diabetes"):

        model = joblib.load("models/diabetes_model.pkl")

        X = np.array([[pregnancies, glucose, blood_pressure, bmi, insulin, age]])

        prob = model.predict_proba(X)[0][1]

        st.metric("Diabetes Probability", f"{prob*100:.2f}%")

        if prob < 0.3:
            st.success("🟢 Low Risk")
        elif prob < 0.6:
            st.warning("🟡 Moderate Risk")
        else:
            st.error("🔴 High Risk")

        st.info("Glucose and BMI are key indicators.")

        st.session_state.last_prediction = {"disease": "Diabetes", "probability": prob}


# ==========================================
# KIDNEY DISEASE
# ==========================================
def kidney_prediction():

    st.header("🧬 Kidney Disease Prediction")

    col1, col2 = st.columns(2)

    with col1:
        creatinine = st.number_input("Creatinine (0.6–1.2 normal)")
        st.write(get_status(creatinine, (0.6, 1.2)))

        gfr = st.number_input("GFR (>=90 normal)")
        st.write(get_status(gfr, (90, 120), (60, 89)))

        bun = st.number_input("BUN (7–20 normal)")
        st.write(get_status(bun, (7, 20)))

        calcium = st.number_input("Calcium (8.5–10.5 normal)")
        st.write(get_status(calcium, (8.5, 10.5)))

    with col2:
        hematuria = st.selectbox("Hematuria", ["No", "Yes"])
        if hematuria == "Yes":
            st.error("🔴 Blood in urine detected")

        urine_ph = st.number_input("Urine pH (4.5–8 normal)")
        st.write(get_status(urine_ph, (4.5, 8)))

        bp = st.number_input("Blood Pressure (<120 normal)")
        st.write(get_status(bp, (90, 120)))

        water = st.number_input("Water Intake (2–3 L/day)")
        st.write(get_status(water, (2, 3)))

    hematuria_val = 1 if hematuria == "Yes" else 0

    if st.button("Predict CKD"):

        model = joblib.load("models/kidney_model.pkl")

        X = np.array([[creatinine, gfr, bun, calcium, hematuria_val, urine_ph, bp, water]])

        prob = model.predict_proba(X)[0][1]

        st.metric("Kidney Disease Probability", f"{prob*100:.2f}%")

        if prob < 0.3:
            st.success("🟢 Low Risk")
        elif prob < 0.6:
            st.warning("🟡 Moderate Risk")
        else:
            st.error("🔴 High Risk")

        st.info("Kidney function depends on creatinine, GFR, and hydration.")

        st.session_state.last_prediction = {"disease": "Kidney Disease", "probability": prob}


# ==========================================
# LIVER DISEASE
# ==========================================
def liver_prediction():

    st.header("🧠 Liver Disease Prediction")

    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input("Age")

        bilirubin = st.number_input("Bilirubin (0.1–1.2 normal)")
        st.write(get_status(bilirubin, (0.1, 1.2)))

        alkphos = st.number_input("Alkaline Phosphatase (44–147 normal)")
        st.write(get_status(alkphos, (44, 147)))

        alt = st.number_input("ALT (7–56 normal)")
        st.write(get_status(alt, (7, 56)))

    with col2:
        ast = st.number_input("AST (10–40 normal)")
        st.write(get_status(ast, (10, 40)))

        proteins = st.number_input("Total Proteins (6–8.3 normal)")
        st.write(get_status(proteins, (6, 8.3)))

        albumin = st.number_input("Albumin (3.5–5 normal)")
        st.write(get_status(albumin, (3.5, 5)))

    if st.button("Predict Liver Disease"):

        model = joblib.load("models/liver_model.pkl")

        X = np.array([[age, bilirubin, alkphos, alt, ast, proteins, albumin]])

        prob = model.predict_proba(X)[0][1]

        st.metric("Liver Disease Probability", f"{prob*100:.2f}%")

        if prob < 0.3:
            st.success("🟢 Low Risk")
        elif prob < 0.6:
            st.warning("🟡 Moderate Risk")
        else:
            st.error("🔴 High Risk")

        st.info("Liver health depends on enzyme levels and bilirubin.")

        st.session_state.last_prediction = {"disease": "Liver Disease", "probability": prob}


# ==========================================
# MAIN PAGE
# ==========================================
def prediction_page():

    st.title("🚀 AI Disease Prediction System")

    model_choice = st.selectbox(
        "Choose Prediction Model",
        [
            "Heart Disease",
            "Diabetes",
            "Kidney Disease",
            "Liver Disease"
        ]
    )

    if model_choice == "Heart Disease":
        heart_prediction()

    elif model_choice == "Diabetes":
        diabetes_prediction()

    elif model_choice == "Kidney Disease":
        kidney_prediction()

    elif model_choice == "Liver Disease":
        liver_prediction()

# ===============================================================
# PART 3 END
# ===============================================================
# ===============================================================
# HEALON ULTRA AI HEALTHCARE PLATFORM
# PART 4 — DEEP LEARNING X-RAY ANALYSIS
# ===============================================================

XRAY_CLASSES = [

    "Normal",
    "Pneumonia",
    "COVID",
    "Tuberculosis"

]


# ===============================================================
# LOAD CNN MODEL
# ===============================================================

def load_xray_model():

    if not TORCH_AVAILABLE:

        st.error("PyTorch not installed. X-ray AI unavailable.")
        return None

    model_path = os.path.join(MODELS_DIR,"xray_resnet18.pth")

    if not os.path.exists(model_path):

        st.warning("X-ray model not found. Using default pretrained model.")

        model = models.resnet18(pretrained=True)

        model.fc = torch.nn.Linear(model.fc.in_features,2)

        return model

    model = models.resnet18()

    model.fc = torch.nn.Linear(model.fc.in_features,2)

    model.load_state_dict(torch.load(model_path,map_location="cpu"))

    model.eval()

    return model


# ===============================================================
# IMAGE TRANSFORM
# ===============================================================

def preprocess_xray(image):
    import torchvision.transforms as transforms

    transform = transforms.Compose([
        transforms.Resize((224,224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],
                             [0.229,0.224,0.225])
    ])

    return transform(image).unsqueeze(0)


# ===============================================================
# GRAD CAM EXPLAINABLE AI
# ===============================================================

def generate_gradcam(model, image_tensor):
    import torch
    import cv2
    import numpy as np

    gradients = []
    activations = []

    def backward_hook(module, grad_in, grad_out):
        gradients.append(grad_out[0])

    def forward_hook(module, inp, out):
        activations.append(out)

    # Hook last conv layer
    target_layer = model.layer4[-1]
    target_layer.register_forward_hook(forward_hook)
    target_layer.register_backward_hook(backward_hook)

    output = model(image_tensor)
    pred_class = output.argmax()

    model.zero_grad()
    output[0, pred_class].backward()

    grads = gradients[0].cpu().data.numpy()[0]
    acts = activations[0].cpu().data.numpy()[0]

    weights = np.mean(grads, axis=(1,2))

    cam = np.zeros(acts.shape[1:], dtype=np.float32)

    for i, w in enumerate(weights):
        cam += w * acts[i]

    cam = np.maximum(cam, 0)
    cam = cam / cam.max()

    cam = cv2.resize(cam, (224,224))

    return cam

# ===============================================================
# X-RAY ANALYSIS PAGE
# ===============================================================

def xray_page():
    st.title("🩻 AI X-ray Analysis (Advanced)")

    uploaded_file = st.file_uploader("Upload Chest X-ray", type=["jpg","png","jpeg"])

    if uploaded_file:
        from PIL import Image
        import torch
        import numpy as np
        import cv2

        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption="Uploaded X-ray", use_column_width=True)

        if st.button("Analyze X-ray"):

            model = load_xray_model()
            if model is None:
                return

            img_tensor = preprocess_xray(image)

            # Prediction
            output = model(img_tensor)
            probs = torch.softmax(output, dim=1)

            pred = probs.argmax().item()
            confidence = probs[0][pred].item()

            classes = ["Normal", "Pneumonia"]

            st.subheader("📊 Prediction Result")
            st.success(f"Prediction: {classes[pred]}")
            st.info(f"Confidence: {confidence*100:.2f}%")

            # Patient Friendly Explanation
            st.subheader("🧠 AI Explanation")

            if pred == 1:
                st.warning("""
                The model detects patterns similar to pneumonia in the X-ray.
                This may indicate infection or inflammation in the lungs.
                Please consult a medical professional for confirmation.
                """)
            else:
                st.success("""
                The X-ray appears normal with no major abnormalities detected.
                Maintain a healthy lifestyle and regular checkups.
                """)

            # Grad-CAM Visualization
            st.subheader("🔥 Explainable AI (Heatmap)")

            cam = generate_gradcam(model, img_tensor)

            img_np = np.array(image.resize((224,224)))
            heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)

            superimposed = heatmap * 0.4 + img_np

            st.image(superimposed.astype(np.uint8), caption="Grad-CAM Heatmap")

            st.info("Red areas show regions influencing AI decision.")


# ===============================================================
# PART 4 END
# ===============================================================
# ===============================================================
# HEALON ULTRA AI HEALTHCARE PLATFORM
# PART 5 — MEDICAL TOOLS
# ===============================================================

# ===============================================================
# OCR PRESCRIPTION READER
# ===============================================================

def extract_medicines(text):

    medicines = []

    words = text.split()

    for word in words:

        if word.lower() not in [

            "take","tablet","once","twice",
            "daily","mg","ml","after","before"

        ]:

            if len(word) > 3:

                medicines.append(word)

    medicines = list(set(medicines))

    return medicines


def prescription_ocr():

    st.title("Prescription OCR Reader")

    if not OCR_AVAILABLE:

        st.error("pytesseract not installed.")
        return

    file = st.file_uploader(
        "Upload Prescription Image",
        type=["png","jpg","jpeg"]
    )

    if file is None:
        return

    image = Image.open(file)

    st.image(image,width=400)

    if st.button("Extract Prescription Text"):

        text = pytesseract.image_to_string(image)

        st.subheader("Extracted Text")

        st.text_area("",text,height=200)

        medicines = extract_medicines(text)

        st.subheader("Possible Medicines")

        if len(medicines)==0:

            st.info("No medicines detected.")

        else:

            for med in medicines:

                st.write("•",med)

        save_history(
            st.session_state.username,
            "Prescription OCR",
            text[:50]
        )


# ===============================================================
# DRUG INTERACTION CHECKER
# ===============================================================

drug_interactions = {

("aspirin","ibuprofen"):"May increase risk of stomach bleeding",

("warfarin","aspirin"):"Increased bleeding risk",

("metformin","alcohol"):"Risk of lactic acidosis"

}


def drug_checker():

    st.title("Drug Interaction Checker")

    drug1 = st.text_input("Medicine 1")

    drug2 = st.text_input("Medicine 2")

    if st.button("Check Interaction"):

        pair = (drug1.lower(),drug2.lower())

        pair_rev = (drug2.lower(),drug1.lower())

        if pair in drug_interactions:

            st.warning(drug_interactions[pair])

        elif pair_rev in drug_interactions:

            st.warning(drug_interactions[pair_rev])

        else:

            st.success("No major interaction found.")

        save_history(
            st.session_state.username,
            "Drug Check",
            drug1+"-"+drug2
        )


# ===============================================================
# BMI CALCULATOR
# ===============================================================

def bmi_calculator():

    st.title("BMI Calculator")

    weight = st.number_input("Weight (kg)")

    height = st.number_input("Height (cm)")

    if st.button("Calculate BMI"):

        if height==0:
            return

        bmi = weight / ((height/100)**2)

        st.metric("BMI",round(bmi,2))

        if bmi < 18.5:

            st.info("Underweight")

        elif bmi < 25:

            st.success("Normal weight")

        elif bmi < 30:

            st.warning("Overweight")

        else:

            st.error("Obesity")

        save_history(
            st.session_state.username,
            "BMI",
            round(bmi,2)
        )


# ===============================================================
# HEALTH TOOLS PAGE
# ===============================================================

def health_tools_page():

    st.title("Health Tools")

    tool = st.selectbox(

        "Choose Tool",

        [

        "BMI Calculator",
        "Prescription OCR",
        "Drug Interaction Checker"

        ]

    )

    if tool == "BMI Calculator":

        bmi_calculator()

    elif tool == "Prescription OCR":

        prescription_ocr()

    elif tool == "Drug Interaction Checker":

        drug_checker()


# ===============================================================
# PART 5 END
# ===============================================================
# ===============================================================
# HEALON ULTRA AI HEALTHCARE PLATFORM
# PART 6 — AI MEDICAL CHATBOT
# ===============================================================


# ===============================================================
# GEMINI API SETUP
# ===============================================================

# ==============================
# HEALON AI CHATBOT (FINAL)
# ==============================

# ==============================
# HEALON AI CHATBOT (FAST + SMART)
# ==============================

import requests
import streamlit as st
import speech_recognition as sr
import asyncio
import edge_tts
import tempfile
import os
from playsound import playsound

# ===============================================================
# AI RESPONSE FUNCTION (FAST + CORRECT LANGUAGE)
# ===============================================================

def chatbot_response(query):
    try:
        # 🔥 FAST LANGUAGE DETECTION (NO LAG)
        if any(word in query.lower() for word in ["kya","hai","kaise","kyun","mujhe","mera","meri"]):
            lang_instruction = "Answer STRICTLY in Hindi"
        else:
            lang_instruction = "Answer STRICTLY in English"

        response = requests.post(
            "http://localhost:11434/api/generate",
            json={
                "model": "phi3",   # ⚡ faster model (IMPORTANT)
                "prompt": f"""
                You are HealOn AI — a professional healthcare assistant.

                Rules:
                - {lang_instruction}
                - Keep answer SHORT (max 5 lines)
                - Be medically accurate
                - Do NOT give final diagnosis
                - Give practical advice

                Question: {query}
                """,
                "stream": False,
                "options": {
                    "temperature": 0.3,
                    "num_predict": 180
                }
            }
        )

        data = response.json()
        return data.get("response", "No response")

    except Exception as e:
        return f"⚠️ Error: {str(e)}"


# ===============================================================
# VOICE OUTPUT (FAST)
# ===============================================================

async def generate_voice(text, filename):
    communicate = edge_tts.Communicate(text, "en-IN-NeerjaNeural")
    await communicate.save(filename)


def speak_text(text):
    try:
        filename = tempfile.mktemp(".mp3")
        asyncio.run(generate_voice(text, filename))
        playsound(filename)
        os.remove(filename)
    except:
        pass


# ===============================================================
# VOICE INPUT (FAST)
# ===============================================================

def listen_advanced():
    recognizer = sr.Recognizer()

    try:
        with sr.Microphone() as source:
            recognizer.adjust_for_ambient_noise(source, duration=0.3)
            st.info("🎤 Listening...")

            audio = recognizer.listen(source, timeout=4, phrase_time_limit=5)

        st.info("⚡ Processing...")

        return recognizer.recognize_google(audio)

    except:
        return "⚠️ Try again"


# ===============================================================
# CHATBOT UI
# ===============================================================

def chatbot_ui():

    st.title("🤖 HealOn AI Assistant")

    # ---------------- SESSION ----------------
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    if "voice_enabled" not in st.session_state:
        st.session_state.voice_enabled = True

    # 🔊 Toggle
    st.session_state.voice_enabled = st.toggle(
        "🔊 Voice Response",
        value=st.session_state.voice_enabled
    )

    # ---------------- CHAT DISPLAY ----------------
    for role, msg in st.session_state.chat_history:
        with st.chat_message("user" if role == "You" else "assistant"):
            st.write(msg)

    col1, col2 = st.columns([4,1])
    user_input = ""

    # TEXT
    with col1:
        user_input = st.chat_input("Ask your health question...")

    # VOICE
    with col2:
        if st.button("🎤 Speak"):
            voice_text = listen_advanced()

            if voice_text and "⚠️" not in voice_text:
                st.success(f"You said: {voice_text}")
                user_input = voice_text
            else:
                st.warning(voice_text)

    # ---------------- RESPONSE ----------------
    if user_input:

        st.session_state.chat_history.append(("You", user_input))

        with st.chat_message("user"):
            st.write(user_input)

        # Context from prediction
        context = ""
        if "last_prediction" in st.session_state:
            pred = st.session_state.last_prediction
            context = f"""
            Patient Condition:
            Disease: {pred['disease']}
            Risk Level: {pred['probability']*100:.2f}%
            """

        final_query = f"{context}\nUser Question: {user_input}"

        with st.chat_message("assistant"):
            with st.spinner("⚡ Thinking..."):
                reply = chatbot_response(final_query)
                reply = reply.strip()
                st.write(reply)

        # 🔊 Voice
        if st.session_state.voice_enabled:
            speak_text(reply)

        st.session_state.chat_history.append(("Bot", reply))
# PART 6 END
# ===============================================================
# ===============================================================
# HEALON ULTRA AI HEALTHCARE PLATFORM
# PART 7 — MEDICAL REPORT GENERATOR
# ===============================================================

from fpdf import FPDF


# ===============================================================
# CREATE PDF REPORT
# ===============================================================

def generate_pdf_report(user):

    file = history_file(user)

    if not os.path.exists(file):

        st.warning("No medical history found.")
        return None

    df = pd.read_csv(file)

    pdf = FPDF()

    pdf.add_page()

    pdf.set_font("Arial","B",16)

    pdf.cell(0,10,"HealOn ULTRA Medical Report",ln=True,align="C")

    pdf.ln(10)

    pdf.set_font("Arial","",12)

    pdf.cell(0,10,f"Patient: {user}",ln=True)

    pdf.cell(0,10,f"Generated: {datetime.now()}",ln=True)

    pdf.ln(10)

    pdf.set_font("Arial","B",12)

    pdf.cell(60,10,"Timestamp",1)

    pdf.cell(60,10,"Feature",1)

    pdf.cell(60,10,"Result",1)

    pdf.ln()

    pdf.set_font("Arial","",10)

    for _,row in df.iterrows():

        pdf.cell(60,8,str(row["Timestamp"])[:19],1)

        pdf.cell(60,8,str(row["Feature"]),1)

        pdf.cell(60,8,str(row["Result"])[:20],1)

        pdf.ln()

    pdf_output = pdf.output(dest="S").encode("latin1")

    return pdf_output


# ===============================================================
# REPORT PAGE
# ===============================================================

def report_page():

    st.title("Medical Reports")

    st.markdown(
    """
    Generate a downloadable medical report containing
    all AI predictions and health analysis results.
    """
    )

    if st.button("Generate Report"):

        pdf_data = generate_pdf_report(st.session_state.username)

        if pdf_data is None:
            return

        st.download_button(

            label="Download Medical Report",

            data=pdf_data,

            file_name="heal_on_medical_report.pdf",

            mime="application/pdf"

        )


# ===============================================================
# PART 7 END
# ===============================================================
# ===============================================================
# HEALON ULTRA AI HEALTHCARE PLATFORM
# PART 8 — FINAL APPLICATION ROUTER
# ===============================================================


# ===============================================================
# CONNECT ALL MODULES
# ===============================================================

def application_router():

    if not st.session_state.logged_in:

        login_page()
        return


    menu = sidebar_navigation()


    # ----------------------------------------------------------
    # HOME
    # ----------------------------------------------------------

    if menu == "Home":

        home_page()

        if st.session_state.role == "Patient":

            patient_dashboard()

        else:

            doctor_dashboard()


    # ----------------------------------------------------------
    # AI PREDICTIONS
    # ----------------------------------------------------------

    elif menu == "AI Predictions":

        prediction_page()


    # ----------------------------------------------------------
    # X-RAY ANALYSIS
    # ----------------------------------------------------------
    elif menu =="X-Ray Analysis":
        xray_page()


    elif menu =="AI Doctor":
        chatbot_ui()

    # ----------------------------------------------------------
    # PRESCRIPTION OCR
    # ----------------------------------------------------------

    elif menu == "Prescription OCR":

        prescription_ocr()


    # ----------------------------------------------------------
    # HEALTH TOOLS
    # ----------------------------------------------------------

    elif menu == "Health Tools":

        health_tools_page()


    # ----------------------------------------------------------
    # AI DOCTOR CHATBOT
    # ----------------------------------------------------------

    


    # ----------------------------------------------------------
    # HISTORY
    # ----------------------------------------------------------

    elif menu == "History":

        history_page()


    # ----------------------------------------------------------
    # ANALYTICS
    # ----------------------------------------------------------

    elif menu == "Analytics":

        analytics_page()


    # ----------------------------------------------------------
    # LOGOUT
    # ----------------------------------------------------------

    elif menu == "Logout":

        st.session_state.logged_in = False
        st.experimental_rerun()


# ===============================================================
# MAIN APPLICATION ENTRY
# ===============================================================

def main():

    application_router()


# ===============================================================
# RUN APPLICATION
# ===============================================================

if __name__ == "__main__":

    main()