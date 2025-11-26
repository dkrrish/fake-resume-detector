# Fake Resume Detection (DistilBERT + Streamlit)

Detects whether a resume is **REAL or FAKE** using a fine-tuned DistilBERT model trained on synthetic Indian resumes.

---

## 🚀 Features
- PDF upload + text paste support
- Real-time resume authenticity detection
- Fine-tuned DistilBERT classifier
- Confidence score display (Fake Probability)
- Easy to deploy using Streamlit

---

## 🛠️ Tech Stack
| Tool | Usage |
|------|-------|
| DistilBERT | NLP model (binary classification) |
| PyTorch | Model backend |
| HuggingFace Transformers | Tokenization + Training |
| Streamlit | Web UI |
| PDFPlumber | PDF text extraction |

---

## 📦 Installation
```bash
pip install -r requirements.txt
