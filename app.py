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
    import google.generativeai as genai
    GEMINI_AVAILABLE = True
except:
    GEMINI_AVAILABLE = False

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

def heart_prediction():

    st.header("Heart Disease AI Prediction")

    st.markdown("Enter patient medical parameters")

    col1,col2 = st.columns(2)

    with col1:

        age = st.slider("Age",20,80)

        sex = st.selectbox("Sex",["Male","Female"])

        cholesterol = st.number_input("Cholesterol",100,600)

        resting_bp = st.number_input("Resting Blood Pressure",80,200)

    with col2:

        max_hr = st.number_input("Max Heart Rate",60,220)

        exercise_angina = st.selectbox("Exercise Induced Angina",["No","Yes"])

        fasting_bs = st.selectbox("Fasting Blood Sugar >120",["No","Yes"])

    sex_val = 1 if sex=="Male" else 0
    angina_val = 1 if exercise_angina=="Yes" else 0
    fbs_val = 1 if fasting_bs=="Yes" else 0

    if st.button("Predict Heart Risk"):

        model = load_model("heart")

        if model is None:
            return

        X = np.array([[

            age,
            sex_val,
            cholesterol,
            resting_bp,
            max_hr,
            angina_val,
            fbs_val

        ]])

        pred = model.predict(X)[0]

        prob = model.predict_proba(X)[0][1]

        st.metric("Heart Disease Probability",f"{prob*100:.2f}%")

        if prob < 0.3:

            st.success("Low Risk")

        elif prob < 0.6:

            st.warning("Moderate Risk")

        else:

            st.error("High Risk")

        save_history(st.session_state.username,"Heart Prediction",prob)

        explain_prediction(model,X,[])


# ===============================================================
# DIABETES PREDICTION
# ===============================================================

def diabetes_prediction():

    st.header("Diabetes AI Prediction")

    col1,col2 = st.columns(2)

    with col1:

        pregnancies = st.number_input("Pregnancies")

        glucose = st.number_input("Glucose Level")

        blood_pressure = st.number_input("Blood Pressure")

    with col2:

        bmi = st.number_input("BMI")

        insulin = st.number_input("Insulin")

        age = st.number_input("Age")

    if st.button("Predict Diabetes"):

        model = load_model("diabetes")

        if model is None:
            return

        X = np.array([[

            pregnancies,
            glucose,
            blood_pressure,
            bmi,
            insulin,
            age

        ]])

        pred = model.predict(X)[0]

        prob = model.predict_proba(X)[0][1]

        st.metric("Diabetes Probability",f"{prob*100:.2f}%")

        if prob < 0.3:

            st.success("Low Risk")

        elif prob < 0.6:

            st.warning("Moderate Risk")

        else:

            st.error("High Risk")

        save_history(st.session_state.username,"Diabetes Prediction",prob)

        explain_prediction(model,X,[])


# ===============================================================
# CKD PREDICTION
# ===============================================================

def kidney_prediction():

    st.header("Kidney Disease Prediction")

    creatinine = st.number_input("Serum Creatinine")

    gfr = st.number_input("Glomerular Filtration Rate")

    bun = st.number_input("Blood Urea Nitrogen")

    blood_pressure = st.number_input("Blood Pressure")

    if st.button("Predict CKD"):

        model = load_model("kidney")

        if model is None:
            return

        X = np.array([[

            creatinine,
            gfr,
            bun,
            blood_pressure

        ]])

        pred = model.predict(X)[0]

        prob = model.predict_proba(X)[0][1]

        st.metric("Kidney Disease Probability",f"{prob*100:.2f}%")

        if prob < 0.3:

            st.success("Low Risk")

        elif prob < 0.6:

            st.warning("Moderate Risk")

        else:

            st.error("High Risk")

        save_history(st.session_state.username,"Kidney Prediction",prob)

        explain_prediction(model,X,[])


# ===============================================================
# LIVER PREDICTION
# ===============================================================

def liver_prediction():

    st.header("Liver Disease Prediction")

    age = st.number_input("Age")

    bilirubin = st.number_input("Total Bilirubin")

    alkphos = st.number_input("Alkaline Phosphatase")

    proteins = st.number_input("Total Proteins")

    if st.button("Predict Liver Disease"):

        model = load_model("liver")

        if model is None:
            return

        X = np.array([[

            age,
            bilirubin,
            alkphos,
            proteins

        ]])

        pred = model.predict(X)[0]

        prob = model.predict_proba(X)[0][1]

        st.metric("Liver Disease Probability",f"{prob*100:.2f}%")

        if prob < 0.3:

            st.success("Low Risk")

        elif prob < 0.6:

            st.warning("Moderate Risk")

        else:

            st.error("High Risk")

        save_history(st.session_state.username,"Liver Prediction",prob)

        explain_prediction(model,X,[])


# ===============================================================
# AI PREDICTION PAGE
# ===============================================================

def prediction_page():

    st.title("AI Disease Prediction")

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

        model.fc = torch.nn.Linear(model.fc.in_features,4)

        return model

    model = models.resnet18()

    model.fc = torch.nn.Linear(model.fc.in_features,4)

    model.load_state_dict(torch.load(model_path,map_location="cpu"))

    model.eval()

    return model


# ===============================================================
# IMAGE TRANSFORM
# ===============================================================

def xray_transform():

    transform = transforms.Compose([

        transforms.Resize((224,224)),
        transforms.ToTensor(),

        transforms.Normalize(
            mean=[0.485,0.456,0.406],
            std=[0.229,0.224,0.225]
        )

    ])

    return transform


# ===============================================================
# GRAD CAM EXPLAINABLE AI
# ===============================================================

def gradcam_visualization(model,image_tensor):

    try:

        gradients = []

        activations = []

        def forward_hook(module,input,output):

            activations.append(output)

        def backward_hook(module,grad_in,grad_out):

            gradients.append(grad_out[0])

        target_layer = model.layer4

        target_layer.register_forward_hook(forward_hook)

        target_layer.register_backward_hook(backward_hook)

        output = model(image_tensor)

        pred = output.argmax()

        output[:,pred].backward()

        grad = gradients[0].mean(dim=[2,3],keepdim=True)

        act = activations[0]

        cam = (grad*act).sum(dim=1).squeeze()

        cam = cam.detach().numpy()

        cam = np.maximum(cam,0)

        cam = cam / cam.max()

        return cam

    except:

        return None


# ===============================================================
# X-RAY ANALYSIS PAGE
# ===============================================================

def xray_page():

    st.title("Deep Learning X-Ray Diagnosis")

    st.markdown(
    """
    Upload a chest X-ray image to analyze potential diseases.
    The AI model uses **ResNet-18 CNN architecture**.
    """
    )

    file = st.file_uploader("Upload X-ray Image",type=["png","jpg","jpeg"])

    if file is None:
        return

    image = Image.open(file).convert("RGB")

    st.image(image,width=350)

    if st.button("Analyze X-ray"):

        model = load_xray_model()

        if model is None:
            return

        transform = xray_transform()

        img_tensor = transform(image).unsqueeze(0)

        with torch.no_grad():

            outputs = model(img_tensor)

            probs = torch.softmax(outputs,1)[0]

        pred_class = XRAY_CLASSES[probs.argmax()]

        confidence = float(probs.max())

        st.metric(
            "Prediction",
            pred_class,
            f"{confidence*100:.2f}% confidence"
        )

        if pred_class == "Normal":

            st.success(
            "The X-ray appears normal with no major abnormalities detected."
            )

        else:

            st.warning(
            f"Possible signs of **{pred_class}** detected. "
            "Please consult a medical professional."
            )

        save_history(
            st.session_state.username,
            "Xray Analysis",
            pred_class
        )

        # -------------------------------------------------
        # GRAD CAM
        # -------------------------------------------------

        st.subheader("Explainable AI — GradCAM Heatmap")

        cam = gradcam_visualization(model,img_tensor)

        if cam is not None:

            fig,ax = plt.subplots()

            ax.imshow(cam,cmap="jet")

            ax.axis("off")

            st.pyplot(fig)

        else:

            st.info("GradCAM visualization unavailable.")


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

def init_gemini():

    if not GEMINI_AVAILABLE:

        return None

    try:

        api_key = st.secrets.get("GEMINI_API_KEY",None)

        if api_key is None:

            api_key = os.environ.get("GEMINI_API_KEY",None)

        if api_key is None:

            st.warning("Gemini API key not configured.")

            return None

        genai.configure(api_key=api_key)

        model = genai.GenerativeModel("gemini-pro")

        return model

    except:

        return None


# ===============================================================
# CHAT HISTORY STORAGE
# ===============================================================

if "chat_history" not in st.session_state:

    st.session_state.chat_history = []


# ===============================================================
# AI RESPONSE FUNCTION
# ===============================================================

def get_ai_response(prompt):

    model = init_gemini()

    if model is None:

        return "AI service currently unavailable."

    try:

        response = model.generate_content(prompt)

        return response.text

    except:

        return "AI could not generate response."


# ===============================================================
# CHATBOT UI
# ===============================================================

def ai_chatbot():

    st.title("AI Medical Assistant")

    st.markdown(
    """
    Ask health questions or understand your AI prediction results.
    This assistant uses a **Large Language Model (LLM)**.
    """
    )

    # show chat history

    for chat in st.session_state.chat_history:

        with st.chat_message(chat["role"]):

            st.write(chat["content"])


    # user input

    prompt = st.chat_input("Ask a medical question...")

    if prompt:

        st.session_state.chat_history.append({

            "role":"user",
            "content":prompt

        })

        with st.chat_message("user"):

            st.write(prompt)


        with st.chat_message("assistant"):

            with st.spinner("AI thinking..."):

                answer = get_ai_response(prompt)

                st.write(answer)

        st.session_state.chat_history.append({

            "role":"assistant",
            "content":answer

        })


# ===============================================================
# AI EXPLANATION FOR PREDICTIONS
# ===============================================================

def ai_prediction_explanation(disease,probability):

    prompt = f"""
    Explain the prediction result to a patient.

    Disease: {disease}
    Probability: {probability}

    Provide a simple explanation and possible precautions.
    """

    return get_ai_response(prompt)


# ===============================================================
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

    elif menu == "X-Ray Analysis":

        xray_page()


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

    elif menu == "AI Doctor":

        ai_chatbot()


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