# 🏋️ Fitness Classification ML Project

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-orange.svg)](https://scikit-learn.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.104+-green.svg)](https://fastapi.tiangolo.com/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Status](https://img.shields.io/badge/Status-Production%20Ready-brightgreen.svg)]()

> **A production-ready machine learning system for fitness classification based on health metrics, achieving 84.77% ROC-AUC performance.**

## 🎯 **Project Overview**

This project demonstrates end-to-end ML engineering capabilities, from data preprocessing and model development to API deployment and production serving. The system predicts whether an individual is "fit" or "not fit" based on health metrics like age, BMI, heart rate, and lifestyle factors.

### **Key Features**
- **Binary Classification**: Predicts fitness status (fit/not fit)
- **Feature Engineering**: Automatic BMI calculation, pulse pressure proxy, age grouping
- **Model Selection**: Compares Logistic Regression, Random Forest, XGBoost, and LightGBM
- **Production API**: FastAPI-based REST API with automatic model serving
- **Comprehensive Evaluation**: ROC-AUC, F1-score, confusion matrices, and SHAP analysis
- **Docker Ready**: Containerized deployment support

## 🚀 **Quick Start**

### **Prerequisites**
- Python 3.8+
- macOS: `brew install libomp` (for XGBoost)
- Virtual environment recommended

### **Installation**
```bash
# Clone the repository
git clone <your-repo-url>
cd fitness-classification-ml

# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### **Run the Project**
```bash
# Use the convenience script (recommended)
./run_project.sh

# Or run individual commands:
./run_project.sh train      # Train the model
./run_project.sh evaluate   # Evaluate performance
./run_project.sh api        # Start API server
./run_project.sh test       # Test the API
```

## 📊 **Model Performance**

| Metric | Score | Status |
|--------|-------|---------|
| **ROC-AUC** | **0.8477** | ✅ **GOOD** (Target: ≥0.85) |
| **F1 Score** | 0.7610 | ✅ |
| **Balanced Accuracy** | 0.7552 | ✅ |
| **Best Threshold** | 0.53 | ✅ |

### **Feature Importance (Top 5)**
1. **Smoking Status** (2.08) - Most critical factor
2. **BMI** (2.05) - Body mass index
3. **Weight** (1.50) - Body weight in kg
4. **Activity Index** (1.15) - Physical activity level
5. **Nutrition Quality** (0.89) - Diet quality score

## 🏗️ **Architecture**

```
┌─────────────────┐    ┌──────────────────┐    ┌─────────────────┐
│   Raw Data      │───▶│  Feature         │───▶│   ML Pipeline   │
│   (CSV)         │    │  Engineering     │    │                 │
└─────────────────┘    └──────────────────┘    └─────────────────┘
                                │                        │
                                ▼                        ▼
                       ┌──────────────────┐    ┌─────────────────┐
                       │  Preprocessing   │    │   FastAPI       │
                       │  Pipeline        │    │   Server        │
                       └──────────────────┘    └─────────────────┘
```

### **Data Flow**
1. **Input**: Health metrics (age, height, weight, heart rate, etc.)
2. **Feature Engineering**: BMI, pulse pressure, age groups
3. **Preprocessing**: Imputation, scaling, encoding
4. **Prediction**: Logistic Regression with calibrated probabilities
5. **Output**: Fitness probability and classification

## 🔧 **API Usage**

### **Single Prediction**
```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "age": 30,
    "height_cm": 175,
    "weight_kg": 70,
    "heart_rate": 65,
    "blood_pressure": 120,
    "sleep_hours": 7.5,
    "nutrition_quality": 8.0,
    "activity_index": 4.5,
    "smokes": "no",
    "gender": "M"
  }'
```

**Response:**
```json
{
  "probability": 0.985,
  "label": 1,
  "threshold": 0.53
}
```

### **Batch Prediction**
```bash
curl -X POST "http://localhost:8000/predict/batch" \
  -H "Content-Type: application/json" \
  -d '{"records": [record1, record2, ...]}'
```

### **API Endpoints**
- `GET /` - API information
- `GET /health` - Health check
- `POST /predict` - Single prediction
- `POST /predict/batch` - Batch predictions
- `GET /model/info` - Model information
- `POST /model/reload` - Reload model

## 📁 **Project Structure**

```
fitness-classification-ml/
├── 📊 src/                    # Core ML modules
│   ├── config.py             # Configuration constants
│   ├── data.py               # Data loading and splitting
│   ├── preprocess.py         # Feature engineering & preprocessing
│   ├── modeling.py           # Model training and selection
│   ├── train.py              # Main training script
│   ├── evaluate.py           # Model evaluation
│   ├── infer.py              # Inference utilities
│   └── utils.py              # Visualization and utilities
├── 🌐 api/                    # FastAPI application
│   └── app.py                # API endpoints
├── 📓 notebooks/              # Jupyter notebooks
│   └── 01_quick_eda.ipynb   # Exploratory data analysis
├── 🎯 artifacts/              # Model artifacts (generated)
├── 📋 requirements.txt        # Python dependencies
├── 🚀 run_project.sh          # Convenience script
├── 📖 README.md               # This file
└── 🚫 .gitignore              # Git ignore rules
```

## 🧪 **Model Development**

### **Algorithms Tested**
1. **Logistic Regression** - Best performer (ROC-AUC: 0.8477)
2. **Random Forest** - ROC-AUC: 0.8209
3. **XGBoost** - ROC-AUC: 0.8353
4. **LightGBM** - ROC-AUC: 0.8153

### **Hyperparameter Tuning**
- **Cross-validation**: 5-fold StratifiedKFold
- **Optimization**: GridSearchCV with ROC-AUC scoring
- **Threshold tuning**: F1-score optimization
- **Model calibration**: CalibratedClassifierCV for tree models

### **Feature Engineering**
- **BMI**: Weight (kg) / Height (m)²
- **Pulse Pressure**: Blood pressure proxy
- **Age Groups**: Young (18-35), Adult (36-65), Elderly (65+)
- **Smoking Normalization**: Standardized to 0/1

## 🚀 **Deployment**

### **Local Development**
```bash
# Start API server
./run_project.sh api

# Access API docs
open http://localhost:8000/docs
```

### **Production Deployment**
```bash
# Build and run with Docker
docker build -t fitness-ml .
docker run -p 8000:8000 fitness-ml

# Or deploy to cloud platforms
# - Heroku
# - AWS Lambda
# - Google Cloud Run
# - Azure Functions
```

## 📈 **Performance Monitoring**

### **Metrics Tracked**
- **Model Performance**: ROC-AUC, F1, Precision, Recall
- **Data Quality**: Missing values, outliers, distributions
- **Feature Importance**: SHAP analysis, permutation importance
- **API Metrics**: Response time, error rates, throughput

### **Visualizations Generated**
- ROC and PR curves
- Confusion matrices
- Feature importance plots
- SHAP summary plots
- Data distribution charts

## 🔍 **Data Schema**

| Feature | Type | Range | Description |
|---------|------|-------|-------------|
| `age` | float | 0-120 | Age in years |
| `height_cm` | float | 100-250 | Height in centimeters |
| `weight_kg` | float | 20-300 | Weight in kilograms |
| `heart_rate` | float | 40-200 | Heart rate (bpm) |
| `blood_pressure` | float | 70-200 | Systolic blood pressure |
| `sleep_hours` | float | 0-24 | Sleep duration |
| `nutrition_quality` | float | 0-10 | Diet quality score |
| `activity_index` | float | 0-10 | Physical activity level |
| `smokes` | str/int | "yes"/"no" or 1/0 | Smoking status |
| `gender` | str | "M"/"F" | Gender |

## 🛠️ **Technologies Used**

- **ML Framework**: scikit-learn, XGBoost, LightGBM
- **API Framework**: FastAPI, Uvicorn
- **Data Processing**: pandas, numpy, scipy
- **Visualization**: matplotlib, seaborn, SHAP
- **Model Persistence**: joblib
- **Development**: Python 3.8+, virtual environments

## 📚 **Learning Outcomes**

This project demonstrates:
- **ML Pipeline Design**: End-to-end ML system architecture
- **Feature Engineering**: Domain knowledge application
- **Model Selection**: Systematic algorithm comparison
- **Production ML**: API development and deployment
- **MLOps Practices**: Model versioning and serving
- **Performance Optimization**: Hyperparameter tuning and calibration

## 🤝 **Contributing**

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📄 **License**

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 👨‍💻 **Author**

**Sahil Mehra** - ML Engineer & Data Scientist

- **GitHub**: [@yourusername](https://github.com/yourusername)
- **LinkedIn**: [Your LinkedIn](https://linkedin.com/in/yourprofile)
- **Portfolio**: [Your Portfolio](https://yourportfolio.com)

## 🙏 **Acknowledgments**

- Dataset source: [Fitness Classification Dataset](link-to-dataset)
- ML community for best practices and libraries
- FastAPI team for the excellent web framework

---

⭐ **Star this repository if you found it helpful!**

---

*Built with ❤️ for the ML community*

