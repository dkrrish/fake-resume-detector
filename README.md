<h1 align="center">📄 Fake Resume Detector 🔍</h1>

<p align="center">
  <b>AI-powered Resume Authentication using DistilBERT (Transformers) + Streamlit</b><br>
  Detects whether a resume is REAL or FAKE using Natural Language Processing.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/NLP-Transformers-blue?style=for-the-badge"/>
  <img src="https://img.shields.io/badge/Model-DistilBERT-green?style=for-the-badge"/>
  <img src="https://img.shields.io/badge/WebApp-Streamlit-red?style=for-the-badge"/>
  <img src="https://img.shields.io/badge/Developer-dkrrish-black?style=for-the-badge"/>
</p>

---

## 🚀 Project Overview
The Fake Resume Detector is an AI/ML system designed to classify resumes as **REAL or FAKE**.  
It supports **PDF uploads and text input**, extracts content, and predicts authenticity using a **fine-tuned DistilBERT model**.

⚡ **Applications**
- HR resume screening  
- Fake profile filtering on job portals  
- Academic verification for student resumes  

---

## 🎯 Features
✔ Detects fake resumes using NLP  
✔ Supports PDF upload + text input  
✔ Confidence score (Fake Probability)  
✔ Feature-aware fine-tuning (realism indicators)  
✔ Streamlit user interface  

---

## 🔧 Tech Stack

| Category | Tools |
|----------|-------|
| Model | DistilBERT (HuggingFace Transformers) |
| Language | Python |
| ML | PyTorch, Scikit-learn |
| Web UI | Streamlit |
| PDF Parsing | pdfplumber |
| Deployment | Local / Cloud |

---

## 🧠 Model Strategy
Instead of a normal classifier, this project **fine-tunes DistilBERT** on synthetic Indian resume datasets.  
We inject credibility signals such as:
- Exaggeration words (e.g., “perfect”, “expert”, “best”)
- Vague terms (“various”, “many”)
- Missing metrics (no percentages, no ₹ values)
- Action verb patterns (“managed”, “developed”)

These features are embedded inside training text as tags, improving accuracy significantly.

---

## 📦 Installation & Setup

### 1️⃣ Clone the repository
```bash
git clone https://github.com/dkrrish/fake-resume-detector.git
