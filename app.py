
import streamlit as st
import joblib

# Load Model and Vectorizer
model = joblib.load("spam_model.pkl")
tfidf = joblib.load("tfidf_vectorizer.pkl")

# Page Configuration
st.set_page_config(
    page_title="Smart Email Spam Detector",
    page_icon="📧",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>

.stApp {
    background: linear-gradient(135deg, #10172A, #1D2850, #31245C);
    color: white;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1100px;
}

.hero {
    background: linear-gradient(120deg, #635BDB, #9B59B6, #2878C8);
    padding: 35px;
    border-radius: 22px;
    text-align: center;
    margin-bottom: 25px;
    box-shadow: 0 10px 30px rgba(0,0,0,0.25);
}

.hero h1 {
    color: white;
    font-size: 38px;
    margin-bottom: 10px;
}

.hero p {
    color: #F0ECFF;
    font-size: 16px;
}

.info-card {
    background: rgba(255,255,255,0.09);
    border: 1px solid rgba(255,255,255,0.18);
    padding: 22px;
    border-radius: 16px;
    text-align: center;
    margin-bottom: 15px;
}

.info-card h3 {
    color: #B9B5FF;
    font-size: 17px;
}

.info-card h2 {
    color: white;
    font-size: 27px;
}

.result-card {
    padding: 25px;
    border-radius: 18px;
    text-align: center;
    margin-top: 20px;
    background: rgba(255,255,255,0.10);
    border: 1px solid rgba(255,255,255,0.2);
}

.result-card h2 {
    color: white;
    font-size: 29px;
}

.result-card p {
    color: #E5E7EB;
    font-size: 16px;
}

.stTextArea textarea {
    background-color: #F8FAFC !important;
    color: #172033 !important;
    border-radius: 12px !important;
    border: 2px solid #8B7CF6 !important;
    font-size: 16px !important;
}

.stButton button {
    background: linear-gradient(90deg, #7165E8, #A855F7);
    color: white;
    border: none;
    border-radius: 12px;
    padding: 12px 25px;
    font-weight: bold;
    width: 100%;
}

.stButton button:hover {
    background: linear-gradient(90deg, #8B5CF6, #6366F1);
    color: white;
    border: none;
}

h2, h3, p, label {
    color: white;
}

footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.markdown("## 📧 Smart Detector")
    st.write("---")
    st.markdown("### About Project")
    st.write(
        "This AI-based application detects "
        "whether an email is Spam or Ham "
        "using Natural Language Processing "
        "and Machine Learning."
    )

    st.write("---")
    st.markdown("### Technologies")
    st.write("🧠 Machine Learning")
    st.write("📝 NLP")
    st.write("📊 TF-IDF")
    st.write("🐍 Python")
    st.write("🌐 Streamlit")

    st.write("---")
    st.caption("BS AI | 5th Semester")
    st.caption("Programming for AI Project")

# Header
st.markdown("""
<div class="hero">
    <h1>📧 Smart Email Spam Detector</h1>
    <p>AI-Powered Email Classification System</p>
    <p>Detect unwanted emails with Machine Learning</p>
</div>
""", unsafe_allow_html=True)

# Information Cards
col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    <div class="info-card">
        <h3>🤖 AI Technology</h3>
        <h2>ML + NLP</h2>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="info-card">
        <h3>🎯 Best Model</h3>
        <h2>Logistic Regression</h2>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="info-card">
        <h3>📈 Model Accuracy</h3>
        <h2>98.10%</h2>
    </div>
    """, unsafe_allow_html=True)

st.markdown("## ✉️ Analyze Your Email")
st.write("Enter an email message below and let AI detect its category.")

# Example Emails
examples = {
    "Select an example": "",
    "Spam Email Example": "Congratulations! You have won a free iPhone. Click here to claim your prize now!",
    "Normal Email Example": "Dear Student, your assignment is due on Monday. Please submit it before the deadline."
}

selected_example = st.selectbox(
    "Try an example email:",
    list(examples.keys())
)

# Email Input
email_text = st.text_area(
    "Email Message",
    value=examples[selected_example],
    height=180,
    placeholder="Paste or type your email message here..."
)

# Prediction
if st.button("🔍 Analyze Email"):

    if not email_text.strip():
        st.warning("Please enter an email message first.")

    else:
        email_features = tfidf.transform([email_text])
        prediction = model.predict(email_features)[0]

        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(email_features)[0]
            confidence = max(probabilities) * 100
        else:
            confidence = None

        st.markdown("## 📊 Detection Result")

        if prediction.lower() == "spam":
            st.markdown(f"""
            <div class="result-card" style="border: 2px solid #EF4444;">
                <h2>🚨 SPAM EMAIL DETECTED</h2>
                <p>This email has been classified as unwanted or suspicious.</p>
            </div>
            """, unsafe_allow_html=True)

        else:
            st.markdown(f"""
            <div class="result-card" style="border: 2px solid #22C55E;">
                <h2>✅ HAM - NORMAL EMAIL</h2>
                <p>This email has been classified as a legitimate email.</p>
            </div>
            """, unsafe_allow_html=True)

        if confidence is not None:
            st.metric("Prediction Confidence", f"{confidence:.2f}%")
            st.progress(int(confidence))

        st.caption(
            "Note: Predictions are based on patterns learned from the training dataset. "
            "Always review suspicious emails carefully."
        )

# Footer
st.write("---")
st.markdown(
    "<center style='color:#C4B5FD;'>"
    "Developed for Programming for AI | BS AI 5th Semester"
    "</center>",
    unsafe_allow_html=True
)
