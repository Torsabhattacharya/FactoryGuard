# 🏭 FactoryGuard: AI Predictive Maintenance System

## 📌 Overview
End-to-end predictive maintenance system using LSTM deep learning to detect machine failures from vibration data in real-time.

## ✨ Key Features
- **LSTM Model** - 85% accuracy on 1.5M vibration samples (6400 Hz)
- **Streamlit Dashboard** - Live monitoring with 3D visualizations
- **Auto Advice** - Maintenance recommendations for each machine

## 🛠️ Tech Stack
`Python` `TensorFlow` `LSTM` `Streamlit` `SQLite` `Scikit-learn` `Plotly`

📊 Dataset (SSFD)
48 files × 32,000 samples = 1.5M data points
3-axis vibration @ 6400 Hz
Classes: 🟢 Normal (E) | 🟡 Warning (B) | 🔴 Alert (S)

📁 Structure
text
FactoryGuard/
├── app.py              # Main dashboard
├── database.py         # SQLite manager
├── requirements.txt    # Dependencies
└── data/               # 48 CSV files