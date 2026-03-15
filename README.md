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

FACTORYGUARD/
│
├── 📁 .vscode/                  # VS Code settings (optional)
├── 📁 __pycache__/              # Python cache (gitignored)
├── 📁 data/                      # Dataset folder
│   └── 📁 ssfd_raw/              # 48 CSV files (E-1.csv, B-1.csv, S-1.csv...)
│
├── 📁 models/                     # Trained models (gitignored)
│   ├── factoryguard_lstm_model.h5
│   └── label_encoder.pkl
│
├── 📄 .env                        # API keys (DO NOT SHARE)
├── 📄 .gitignore                  # Git ignore rules
├── 📄 app.py                      # Main Streamlit dashboard
├── 📄 database.py                 # SQLite database manager
├── 📄 factoryguard.db              # SQLite database file
├── 📄 FactoryGuard.ipynb           # Jupyter notebook for development
├── 📄 hyperparameter_tuning.py     # Model tuning utilities
├── 📄 knowledge_base.txt           # Maintenance knowledge base
├── 📄 README.md                    # Project documentation
├── 📄 requirements.txt              # Python dependencies
└── 📄 visualization.py              # Advanced plotting functions
