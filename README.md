# 🚀 ASD-MTD Isolated Production Deployment Workspace

This directory contains the **clean, isolated, clinical-grade production code and model weights** for the ASD Kinematic Screening and Diagnostics platform. All raw datasets, exploratory Jupyter notebooks, and scratch files have been excluded to keep the deployment package lightweight, secure, and fast to build.

---

## 📂 Deployment Package Structure

* **`models/`**: Complete module for deep neural pipelines, event transformers, local body-centric kinematic processors, and temporal attention mechanisms.
* **`saved_models_6/`**: Pre-trained weights for the **V6 model (5 folds)**.
* **`saved_models_9/`**: Pre-trained weights for the **V9 model (5 folds)**.
* **`saved_models_v10/`**: Pre-trained weights for the **V10 model (5 folds)**.
* **`templates/` & `static/`**: High-performance, responsive HTML/CSS/JS frontend dashboard with clinical gait analysis visualizations and attention overlays.
* **`app.py`**: Production-grade FastAPI backend serving predictions and dynamic PDF clinical report generation.
* **`inference.py`**: Automated gait normalization, 3D Body Orientation Alignment (camera-invariant rotation transformation), and kinematic metric calculations.
* **`config.py`**: Central system parameters, hyperparameters, and decision/risk thresholds (`0.50` decision boundary).
* **`train.py` & `dataset.py`**: Lightweight, regularized multi-fold training setup (with Mixup, Cosine Annealing, and Label Smoothing).
* **`clinical_evaluation_suite.py`**: Exhaustive clinical benchmarking and cohort diagnostics toolkit.
* **`Dockerfile` & `.dockerignore`**: Optimized Docker container configuration (CPU-targeted, multi-platform ready).

---

## 🛠️ How to Run Locally

### 1. Set Up Environment
Create a virtual environment and install the CPU-optimized, lightweight dependencies:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Launch Server
Start the FastAPI server:
```bash
python app.py
```
Open **`http://localhost:8000`** in your browser. All **15 models** will initialize, and the web diagnostic dashboard will be fully operational.

---

## 🐳 How to Dockerize (Local / Server)

Build the lightweight container image:
```bash
docker build -t asd-diagnostic-app .
```

Run the container:
```bash
docker run -p 8000:8000 asd-diagnostic-app
```

---

## ☁️ How to Deploy (Render, AWS, GCP)

### 📌 Render Deployment
1. Connect this repository to your **Render** dashboard.
2. Select **Web Service**.
3. Configure the following:
   * **Runtime**: `Docker`
   * **Docker Build Context**: `deploy`
   * **Dockerfile Path**: `Dockerfile`
   * **Plan**: `Basic` or `Starter` (Works flawlessly on CPU-only).
4. Click **Deploy**. Render will automatically build the container and spin it up on your public URL!

### 📌 AWS / GCP / DigitalOcean
Push the Docker image to your container registry (ECR/GCR) and deploy it to:
* **GCP Cloud Run** (Serverless, highly scalable, very cheap).
* **AWS App Runner** or **ECS**.
