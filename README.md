<p align="center">
  <img src="images/banner.png" alt="Loan Approval Predictor banner" width="100%">
</p>

<h1 align="center">💰 Loan Approval Predictor 🌳</h1>

<p align="center">
  A <b>Decision Tree Classifier</b> web app that predicts whether a loan application will be
  <b>Approved ✅</b> or <b>Rejected ❌</b> — built with scikit-learn 🧠 and deployed with Streamlit 🚀
</p>

<p align="center">
  🔗 <b>Live Demo:https://loan-approval-predictor-website-infd5uvugjfxzongzkbtdc.streamlit.app/
</p>

---

## 📋 Overview

This app takes 11 applicant details 📝 and predicts the loan outcome in real time ⚡, along with the model's confidence for each class 📊. It also lets you peek under the hood 🔍 — see which features drive the decision and visualize the full trained decision tree 🌳.

**📂 Dataset:** [Loan Approval Prediction Dataset](https://www.kaggle.com/datasets/architsharma01/loan-approval-prediction-dataset) — 4,269 loan applications with applicant financial and demographic details.

---

## ✨ Features

- 🎛️ **Interactive sidebar form** — sliders and inputs for every applicant feature
- ⚡ **Instant prediction** — Approved / Rejected with a single click
- 📊 **Confidence chart** — probability breakdown for each class
- 🔍 **Transparent input review** — see the exact encoded row sent to the model
- 🌳 **Model insights tab** — feature importance chart + full decision tree diagram
- 💾 **Pre-trained model included** — no training required to run the app

---

## 🖼️ App Preview

<p align="center">
  <img src="images/app_mockup.png" alt="App UI preview" width="100%">
</p>

> 💡 This is a UI preview illustrating the app's layout. Run it locally (see below) to interact with the real thing!

---

## ⚙️ How It Works

<p align="center">
  <img src="images/architecture.png" alt="Architecture diagram" width="100%">
</p>

1. 📄 Raw applicant data lives in `loan_approval_dataset.csv`
2. 🧹 `train_and_save_model.py` cleans the data, encodes categorical fields, and trains the Decision Tree
3. 📦 The trained model + encoders are pickled into `loan_model.pkl`
4. 🖥️ `app.py` loads the pickle and serves predictions through a Streamlit UI
5. ✅ You get an instant Approved / Rejected result with confidence scores

---

## 🧠 Model Details

| Parameter | Value |
|---|---|
| 🌳 **Algorithm** | Decision Tree Classifier |
| 📚 **Library** | scikit-learn |
| 📏 **Max Depth** | 4 (kept shallow for interpretability & to reduce overfitting) |
| 🧮 **Criterion** | Gini impurity |
| ✂️ **Train/Test Split** | 80% / 20%, stratified |

### 🔢 Input Features
`no_of_dependents` · `education` · `self_employed` · `income_annum` · `loan_amount` · `loan_term` · `cibil_score` · `residential_assets_value` · `commercial_assets_value` · `luxury_assets_value` · `bank_asset_value`

### 🎯 Target
`loan_status` → **Approved** ✅ or **Rejected** ❌

---

## 📂 Project Structure

```
streamlit_loan_app/
├── app.py                    # 🖥️ Streamlit web app
├── train_and_save_model.py   # 🧹 Trains the model and saves loan_model.pkl
├── loan_model.pkl            # 📦 Pre-trained model + encoders (ready to use)
├── loan_approval_dataset.csv # 📄 Training dataset
├── requirements.txt          # 📋 Python dependencies
├── images/                   # 🖼️ README graphics (banner, diagram, mockup)
└── README.md                 # 📘 You are here
```

---

## 🚀 Getting Started

### 1️⃣ Clone the repository
```bash
git clone https://github.com/<your-username>/loan-approval-predictor.git
cd loan-approval-predictor
```

### 2️⃣ Install dependencies
```bash
pip install -r requirements.txt
```

### 3️⃣ (Optional) Retrain the model
A pre-trained `loan_model.pkl` is already included, but you can regenerate it any time:
```bash
python train_and_save_model.py
```

### 4️⃣ Run the app
```bash
streamlit run app.py
```
🌐 The app will open automatically at `http://localhost:8501`

---

## ☁️ Deploying to Streamlit Community Cloud

1. 📤 Push this folder to a public GitHub repository
2. 🌍 Go to [share.streamlit.io](https://share.streamlit.io) and click **New app**
3. 🔗 Select your repo, branch, and set the main file path to `app.py`
4. ⚠️ **Important:** Set your Python version under **Advanced Settings → Python version** at deploy time — do **not** rely on a `runtime.txt` file, as it's not reliably picked up
5. 🚀 Click **Deploy**

---

## 🛠️ Tech Stack

- 🐍 **Python 3**
- 🎈 **Streamlit** — web app framework
- 🤖 **scikit-learn** — model training & inference
- 🐼 **Pandas / NumPy** — data handling
- 📊 **Matplotlib** — decision tree visualization

---

## ⚠️ Disclaimer

This project is for **educational and portfolio purposes only** 🎓. Predictions are based on a historical dataset and should **not** be used for real lending or financial decisions.

---


## 🙋 Author
Bishal Tamang

Built by **Bishal** 👨‍💻 as part of an end-to-end ML portfolio — from EDA to deployment.
⭐ Star this repo if you found it useful, and feel free to open an issue if you spot something to improve!
