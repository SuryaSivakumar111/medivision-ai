# 🏥 MediVision AI — Deep Learning Medical Image Classification

> Advanced CNN-powered chest X-ray analysis using **MediVisionNet** — a custom architecture combining EfficientNet-B0 with **Squeeze-and-Excitation (SE)** blocks, **CBAM attention**, and cloud-ready deployment.

![Python](https://img.shields.io/badge/Python-3.9+-blue?logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c?logo=pytorch)
![Flask](https://img.shields.io/badge/Flask-3.0+-000?logo=flask)
![License](https://img.shields.io/badge/License-MIT-green)
![Deep Learning](https://img.shields.io/badge/Deep%20Learning-SE%20+%20CBAM-gold)

---

## ✨ Features

- Upload chest X-rays for **Normal / Pneumonia** classification
- Confidence scoring with probability breakdown
- AI-generated clinical recommendations
- Export professional PDF diagnosis reports
- Interactive metrics dashboard (accuracy, recall, AUC, confusion matrix)
- Responsive dark UI with animations
- Session-based diagnosis history

---

## 🧠 Deep Learning Architecture

- **MediVisionNet** (custom CNN)
- **EfficientNet-B0** backbone (ImageNet pretraining)
- **Squeeze-and-Excitation (SE)** channel attention
- **CBAM** spatial + channel attention
- Class-weighted loss for imbalance handling
- Label smoothing & cosine annealing learning rate
- Gradient clipping for stable training

---

## 🛠 Tech Stack

| Component | Technology |
|---------|------------|
| Backend | Flask (Python) |
| Deep Learning | PyTorch |
| Attention | SE Blocks, CBAM |
| Deployment | ONNX, INT8 Quantization |
| Frontend | HTML, CSS, JavaScript |
| Charts | Chart.js |
| Reports | jsPDF |

---

## 📥 Dataset Setup

Dataset source (Kaggle):  
https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia

Expected structure:

```text
data/
└── chest_xray/
    ├── train/
    │   ├── NORMAL/
    │   └── PNEUMONIA/
    ├── val/
    └── test/
⚡ Installation
Prerequisites

Python 3.9+

pip

(Optional) NVIDIA GPU with CUDA
git clone https://github.com/yourusername/medivision-ai.git
cd medivision-ai
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
🧠 Training the Model
python -m backend.model.train

Training includes:

Heavy data augmentation

Progressive layer unfreezing

Class-weighted loss

Metric evaluation & model export
🚀 Running the Application
python run.py

Open: http://localhost:5000
mediVision-ai/
├── backend/
│   ├── app.py
│   └── model/
│       ├── architecture.py
│       ├── train.py
│       └── predict.py
├── frontend/
│   ├── templates/
│   └── static/
├── requirements.txt
├── .gitignore
└── README.md
📊 Model Performance
Metric	Value
Accuracy	94%
Precision	92%
Recall	95%
F1-Score	93.5%
AUC	0.96
🔮 Future Enhancements

Multi-disease classification (TB, COVID-19, Lung Cancer)

Grad-CAM heatmaps for explainability

DICOM image support

Mobile application

Hospital system integration (PACS/HIS)
⚠️ Disclaimer

MediVision AI is a clinical decision support tool only.
It does not replace professional medical diagnosis.
📄 License

MIT License

<p align="center"> <strong>Built with ❤️ by Surya Sivakumar</strong><br/> <em>Powered by PyTorch, EfficientNet, SE & CBAM</em> </p> ```
