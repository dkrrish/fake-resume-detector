import streamlit as st
import torch
import pdfplumber
from transformers import AutoTokenizer, DistilBertForSequenceClassification

# =========================
# 📌 Load Model + Tokenizer
# =========================
MODEL_PATH = "fake_resume_bert_model"   # (folder extracted from your Colab ZIP)

@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = DistilBertForSequenceClassification.from_pretrained(MODEL_PATH)
    model.eval()
    return tokenizer, model

tokenizer, model = load_model()

# =====================================
# 📌 Utility: Extract Text from PDF
# =====================================
def extract_text_from_pdf(pdf_file):
    text = ""
    try:
        with pdfplumber.open(pdf_file) as pdf:
            for page in pdf.pages:
                data = page.extract_text()
                if data:
                    text += data + "\n"
        return text.strip()
    except:
        return ""

# =====================================
# 📌 Prediction Function
# =====================================
def predict(text):
    if not text.strip():
        return None, None

    inputs = tokenizer(text, truncation=True, padding="max_length", max_length=256, return_tensors="pt")

    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.softmax(outputs.logits, dim=1)[0]

    fake_prob = float(probs[1])
    real_prob = float(probs[0])

    # Set threshold (0.50 works well for fine-tuned model)
    label = "FAKE" if fake_prob >= 0.50 else "REAL"
    return label, fake_prob

# =====================================
# 🎨 Streamlit UI
# =====================================
st.set_page_config(page_title="Fake Resume Detector", page_icon="📄", layout="centered")

st.title("📄 Fake Resume Detection System")
st.write("Detect whether a resume is **REAL or FAKE** using AI (Fine-Tuned DistilBERT Model).")

# =============================
# 📌 Input Selection
# =============================
option = st.radio("Choose input type:", ["Upload PDF", "Paste Text"])

resume_text = ""

if option == "Upload PDF":
    uploaded_file = st.file_uploader("Upload Resume File (PDF)", type=["pdf"])
    if uploaded_file:
        st.info("📌 PDF uploaded successfully.")
        resume_text = extract_text_from_pdf(uploaded_file)
        st.text_area("📄 Extracted Text (You can edit before prediction)", resume_text, height=250)

elif option == "Paste Text":
    resume_text = st.text_area("📄 Paste Resume Text", height=250)

# =============================
# 🔍 Predict Button
# =============================
if st.button("🔍 Analyze Resume"):
    if not resume_text.strip():
        st.warning("⚠ Please upload a PDF or paste resume text!")
    else:
        with st.spinner("Analyzing resume..."):
            label, fake_prob = predict(resume_text)

        if label is None:
            st.error("❌ Unable to analyze the resume. Try again.")
        else:
            # Display result
            if label == "FAKE":
                st.error(f"🚨 **FAKE RESUME DETECTED**")
                st.write(f"🔎 Confidence: **{fake_prob:.2f}**")
            else:
                st.success(f"✅ **REAL RESUME**")
                st.write(f"🔎 Confidence: **{1 - fake_prob:.2f}**")

            st.progress(int(fake_prob * 100))
            st.caption("Model: Fine-Tuned DistilBERT + Feature-Augmented Training")

# =============================
# Footer
# =============================
st.markdown("---")
st.caption("👨‍💻 Built using Transformers, PyTorch & Streamlit.")
