#  Stroke Prediction System

A machine learning-based web application that predicts the likelihood of stroke based on selected patient health, demographic, and lifestyle characteristics.

## Project Overview

Stroke is a serious medical condition that can occur when blood flow to the brain is interrupted. Early identification of potential risk factors can support awareness and preventive healthcare.

This project develops a machine learning classification system using the **Healthcare Stroke Dataset** and deploys the trained model as an interactive **Streamlit web application**.

The application allows users to enter patient information and receive a predicted stroke risk along with the model's predicted probability.

> **Note:** This application is developed for educational and academic purposes only. It is not a medical diagnostic tool and should not replace professional medical advice.

## Objectives

* Understand and preprocess healthcare data.
* Perform exploratory data analysis (EDA).
* Handle missing values and categorical variables.
* Address class imbalance using SMOTE.
* Train and compare multiple machine learning classification models.
* Evaluate models using appropriate classification metrics.
* Perform hyperparameter tuning.
* Select and save the final trained model.
* Develop an interactive Streamlit application.
* Deploy the application for online access.

## Dataset Information

**Dataset:** Healthcare Stroke Dataset

| Information            | Details        |
| ---------------------- | -------------- |
| Total Records          | 5,110          |
| Total Original Columns | 12             |
| Target Variable        | `stroke`       |
| Missing Values         | BMI            |
| Missing BMI Values     | 201            |
| Final Input Features   | 10             |
| Class Balancing        | SMOTE          |
| Feature Scaling        | StandardScaler |

### Input Features

* Gender
* Age
* Hypertension
* Heart Disease
* Ever Married
* Work Type
* Residence Type
* Average Glucose Level
* BMI
* Smoking Status

### Target Variable

`stroke`

* `0` → No stroke
* `1` → Stroke

##  Data Preprocessing

The following preprocessing steps were performed:

1. Checked the dataset structure and data types.
2. Checked for missing values.
3. Filled the 201 missing BMI values using median imputation.
4. Checked for duplicate records.
5. Removed the `id` column because it does not contribute meaningful predictive information.
6. Identified categorical features.
7. Encoded categorical variables into numerical values.
8. Separated features and target variable.
9. Split the data into training and testing sets using stratification.
10. Applied feature scaling using `StandardScaler`.
11. Applied **SMOTE** to the training data to address class imbalance.

## Machine Learning Models

The following classification algorithms were evaluated:

* Logistic Regression
* Decision Tree
* Random Forest
* Support Vector Machine (SVM)
* K-Nearest Neighbors (KNN)

Because the dataset contains a significant class imbalance, **F1-score** was considered an important metric when comparing model performance.

## Model Development

The selected model was further optimized using **GridSearchCV** with 5-fold cross-validation and F1-score as the scoring metric.

The final trained model was saved as:

`stroke_prediction_model.pkl`

The fitted feature scaler was saved as:

`scaler.pkl`

These files are used by the Streamlit application to generate predictions.

## Model Evaluation

The models were evaluated using:

* Accuracy
* Precision
* Recall
* F1-score
* Confusion Matrix
* Classification Report

F1-score was emphasized because accuracy alone can be misleading when the target classes are highly imbalanced.

## Streamlit Application

The web application provides an interactive interface where users can enter:

* Gender
* Age
* Hypertension
* Heart Disease
* Ever Married
* Work Type
* Residence Type
* Average Glucose Level
* BMI
* Smoking Status

After clicking **Predict Stroke Risk**, the application displays:

* Predicted stroke risk
* Predicted stroke probability
* Patient input summary
* Appropriate risk message

## Technologies Used

* **Python**
* **Pandas**
* **NumPy**
* **Scikit-learn**
* **Imbalanced-learn**
* **Joblib**
* **Streamlit**
* **Google Colab**
* **GitHub**

## Project Structure

```text
Stroke-Prediction-Application/
│
├── app.py
├── requirements.txt
├── stroke_prediction_model.pkl
├── scaler.pkl
├── README.md
└── .gitignore
```

## How to Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/aswathysudharsanan02/Stroke-Prediction-Application.git
```

### 2. Open the project folder

```bash
cd Stroke-Prediction-Application
```

### 3. Install the required packages

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit application

```bash
streamlit run app.py
```

The application will open in your browser.

## Deployment

The application is designed for deployment using **Streamlit Community Cloud**.

The deployment uses:

* `app.py` as the main application file.
* `requirements.txt` for Python dependencies.
* `stroke_prediction_model.pkl` for the trained machine learning model.
* `scaler.pkl` for feature scaling.

## Medical Disclaimer

This project is intended strictly for educational and academic purposes.

The predictions generated by this application are **machine learning estimates and not medical diagnoses**. Users should not make healthcare decisions based solely on the output of this application. Professional medical advice should always be obtained from a qualified healthcare professional.

##  Author
  ## TEAM 1

**Akshaya B**
**Alister Jacob Rebeiro**
**Aswathy Sudharsanan**

Machine Learning & Data Analytics Project

---

