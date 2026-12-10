<div align="center">

# 🩺 Diabetes Prediction using K-Nearest Neighbors

### An interactive machine-learning dashboard built with Python, Scikit-learn & Streamlit

<p>
  <img alt="Python" src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white">
  <img alt="Scikit-learn" src="https://img.shields.io/badge/Scikit--learn-KNN-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white">
  <img alt="Streamlit" src="https://img.shields.io/badge/Streamlit-App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white">
  <img alt="Status" src="https://img.shields.io/badge/Project-Educational-2EA44F?style=for-the-badge">
</p>

**A simple, interactive way to explore a trained KNN classification model and understand its predictions.**

</div>

---

## ✨ Project highlights

- **Interactive prediction page** — enter eight input values and run the saved KNN model.
- **Dataset explorer** — inspect the dataset, target distribution, averages, and descriptive statistics.
- **Model information** — understand the workflow used in the Jupyter Notebook.
- **Consistent preprocessing** — recreates the notebook's `StandardScaler` using the same training split.
- **Download option** — export the dataset from the dashboard as a CSV file.

> ⚠️ **Important:** This project is for learning and demonstration only. It is not a medical device, diagnostic service, or substitute for professional healthcare advice. A model output must not be used to make health decisions.

## 🧠 About the project

This project uses the **K-Nearest Neighbors (KNN)** supervised machine-learning algorithm to classify records into the two target classes represented in the dataset's `diabetes` column (`0` and `1`).

KNN makes a prediction by comparing a new data point with nearby examples in the training data. Since KNN is distance-based, the notebook standardizes the input features before training and prediction.

### Model workflow

```text
         Diabetes dataset (CSV)
                   |
                   v
        Separate features and target
                   |
                   v
       Train/test split (80% / 20%)
       stratify=y, random_state=42
                   |
                   v
         StandardScaler fitting
                   |
                   v
       KNN classifier (k = 5)
                   |
                   v
        Test-set predictions
                   |
                   v
            Accuracy score
                   |
                   v
         Streamlit web dashboard
```

## 📊 Dataset information

The supplied file is `diabetes_knn_dataset.csv`.

- **Records:** 1,000
- **Input features:** 8
- **Target column:** `diabetes`
- **Target values:** `0` and `1`

| Feature | Description |
|---|---|
| `age` | Age in years |
| `bmi` | Body mass index |
| `glucose` | Glucose measurement |
| `blood_pressure` | Blood pressure measurement |
| `insulin` | Insulin measurement |
| `cholesterol` | Cholesterol measurement |
| `family_history` | Family history indicator (0/1) |
| `physical_activity_hrs_week` | Physical activity hours per week |
| `diabetes` | Target class (0/1) |

The descriptions and units above follow the column names and values supplied with this project; consult the original dataset documentation before interpreting measurements clinically.

## 🤖 Model details

| Setting | Value |
|---|---|
| Algorithm | K-Nearest Neighbors Classifier |
| Estimator | `KNeighborsClassifier` |
| Number of neighbors | `5` |
| Test size | `0.20` |
| Split strategy | Stratified |
| Random state | `42` |
| Scaling | `StandardScaler` |
| Target | `diabetes` |

The notebook calculates accuracy with `accuracy_score`. The app loads the supplied trained classifier from `kn_model.joblib`.

### Preprocessing detail

The notebook fits `StandardScaler` on the training portion of the data and transforms both training and test data. The supplied `kn_model.joblib` contains the KNN estimator, but the notebook does not save the fitted scaler separately.

To keep predictions consistent with the notebook's workflow, `app.py` repeats the same stratified train/test split (`test_size=0.2`, `random_state=42`) and fits a new scaler on that training split. If you retrain the model with a different split or preprocessing, save and load the matching scaler alongside the model.

## 🗂️ Project structure

Keep these files together in one folder:

```text
diabetes-knn-project/
│
├── app.py                      # Streamlit dashboard
├── knn.ipynb                   # Model development notebook
├── diabetes_knn_dataset.csv    # Dataset (1,000 rows)
├── kn_model.joblib             # Trained KNN classifier
├── requirements.txt            # Python dependencies
└── README.md                   # Project documentation
```

## ⚙️ Installation & setup

### 1. Clone or download the project

If the project is hosted in a Git repository:

```bash
git clone <your-repository-url>
cd <your-project-folder>
```

Or download the project files and open the project folder in your terminal.

### 2. Create a virtual environment (recommended)

**Windows**
```bash
python -m venv .venv
.venv\Scripts\activate
```

**macOS / Linux**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit app

```bash
streamlit run app.py
```

Streamlit will display a local URL in your terminal. Open that URL in your browser.

## 🖥️ Using the application

### Prediction
1. Open **Prediction** from the sidebar.
2. Enter the eight input values.
3. Select whether family history is present.
4. Click **Run model prediction**.
5. Review the model's class output and, where available, its class probabilities.

### Dataset explorer
- View the number of records in each target class.
- Explore average feature values.
- Preview the first 20 rows.
- Review descriptive statistics.
- Download the CSV dataset.

### About the model
Review the KNN workflow, features, and preprocessing explanation.

## 📦 Dependencies

The project's `requirements.txt` lists:

```text
pandas
joblib
scikit-learn==1.9.0
streamlit
```

Use a Python version supported by the installed package versions. The saved Scikit-learn model was created with Scikit-learn `1.9.0`; loading joblib/pickle-based models across different Scikit-learn versions is not guaranteed to be compatible. For the most reproducible result, install the version used to train the model.

## 🔧 Troubleshooting

| Issue | What to check |
|---|---|
| Dataset not found | Keep `diabetes_knn_dataset.csv` beside `app.py`. |
| Model not found | Keep `kn_model.joblib` beside `app.py`. |
| Module not found | Activate the virtual environment and run `pip install -r requirements.txt`. |
| Model loading warning/error | Check the Scikit-learn version used to create the model. |
| App does not open | Confirm Streamlit started successfully and open the local URL shown in the terminal. |

## 🚀 Possible future improvements

- Save the fitted scaler together with the trained model in a Scikit-learn `Pipeline`.
- Add model evaluation metrics such as precision, recall, F1-score, and a confusion matrix.
- Add cross-validation and hyperparameter tuning for `n_neighbors`.
- Add input validation based on documented dataset ranges.
- Track model and dataset versions for reproducibility.

## 👨‍💻 Tools & technologies

- **Python** — programming language
- **Pandas** — dataset handling
- **Scikit-learn** — preprocessing and KNN classification
- **Joblib** — model persistence
- **Streamlit** — interactive web application
- **Jupyter Notebook** — model experimentation

---

<div align="center">

**Made for learning and exploring machine learning.**

*Always seek qualified medical advice for health concerns.*

</div>
