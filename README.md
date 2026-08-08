# Diabetes Prediction Model

A machine learning classification project that predicts whether a patient is likely to have diabetes based on diagnostic and demographic measurements.

> **Educational project:** This model is intended for learning and experimentation with machine learning classification. It is **not a medical diagnostic tool** and should not be used for clinical decisions.

## Project Overview

This project uses the **Pima Indians Diabetes dataset** to build and compare multiple machine learning classification models for diabetes prediction.

The workflow covers:

* Dataset loading and inspection
* Data preprocessing
* Handling invalid zero values
* Train-test splitting
* Feature scaling
* Training multiple classification models
* Model comparison
* Performance evaluation
* Confusion matrix and ROC curve visualization
* Feature importance analysis
* Prediction for new patient data

## Machine Learning Models

The project compares three classification algorithms:

* Logistic Regression
* Decision Tree
* Random Forest

The models are trained on the same preprocessed dataset and evaluated using multiple classification metrics.

## Dataset

The project uses the **Pima Indians Diabetes dataset**.

The dataset contains 768 records and the following features:

| Feature                  | Description                                     |
| ------------------------ | ----------------------------------------------- |
| Pregnancies              | Number of pregnancies                           |
| Glucose                  | Plasma glucose concentration                    |
| BloodPressure            | Diastolic blood pressure                        |
| SkinThickness            | Triceps skin fold thickness                     |
| Insulin                  | 2-Hour serum insulin                            |
| BMI                      | Body Mass Index                                 |
| DiabetesPedigreeFunction | Diabetes pedigree function                      |
| Age                      | Age of the patient                              |
| Outcome                  | Target variable: 0 = non-diabetic, 1 = diabetic |

## Data Preprocessing

Several measurements contain zero values that are not physiologically meaningful for the corresponding feature.

The project handles zero values in:

* Glucose
* BloodPressure
* SkinThickness
* Insulin
* BMI

These values are replaced with the median of the corresponding non-zero observations.

The dataset contains:

* **500 non-diabetic records**
* **268 diabetic records**

## Train-Test Split

The dataset is divided into:

* **80% training data**
* **20% testing data**

A stratified split with `random_state=42` is used to preserve the class distribution between the training and testing datasets.

This results in:

* Training set: 614 records
* Test set: 154 records

## Feature Scaling

`StandardScaler` from Scikit-learn is used to standardize the input features.

The scaler is fitted using the training data and then applied to both training and test data.

The trained scaler is saved as:

```text
diabetes_scaler.pkl
```

## Model Evaluation

The models are evaluated using:

* Accuracy
* Precision
* Recall
* F1-score
* ROC-AUC
* Confusion Matrix
* ROC Curve

The ROC-AUC results from the experiment are:

| Model               | Accuracy | ROC-AUC |
| ------------------- | -------: | ------: |
| Logistic Regression |     0.71 |  0.8130 |
| Decision Tree       |     0.68 |  0.6357 |
| Random Forest       |     0.74 |  0.8151 |

Based on the recorded experiment, **Random Forest** achieved the highest ROC-AUC and accuracy among the three models.

## Feature Importance

Random Forest feature importance is used to understand which input variables contribute most to the model's predictions.

In the experiment, **Glucose** was the most influential feature, followed by:

* BMI
* DiabetesPedigreeFunction
* Age

## Prediction on New Data

The project includes a prediction function that can be used with new patient information.

Example:

```python
example_patient = {
    "Pregnancies": 2,
    "Glucose": 120,
    "BloodPressure": 70,
    "SkinThickness": 20,
    "Insulin": 79,
    "BMI": 25.0,
    "DiabetesPedigreeFunction": 0.5,
    "Age": 33
}

predict_new_patient(
    example_patient,
    model_name="Random Forest"
)
```

The function applies the saved preprocessing scaler, loads the selected trained model, and returns the predicted class and probability when supported by the model.

## Project Structure

```text
diabetes-prediction-ml/
│
├── Disease_prediction.ipynb
├── diabetes_scaler.pkl
├── model_Decision_Tree.pkl
├── model_Logistic_Regression.pkl
├── model_Random_Forest.pkl
└── README.md
```

The notebook automatically downloads the dataset if it is not already available locally.

## Technologies Used

* Python
* Pandas
* NumPy
* Scikit-learn
* Matplotlib
* Seaborn
* Joblib
* Jupyter Notebook

## How to Run

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/diabetes-prediction-ml.git
cd diabetes-prediction-ml
```

### 2. Install the required libraries

```bash
pip install pandas numpy scikit-learn matplotlib seaborn joblib jupyter
```

### 3. Launch Jupyter Notebook

```bash
jupyter notebook
```

Open:

```text
Disease_prediction.ipynb
```

Run the notebook cells sequentially to reproduce the analysis and model training.

## Key Learning Outcomes

This project demonstrates practical understanding of:

* Binary classification
* Data preprocessing
* Handling invalid values
* Train-test splitting
* Feature scaling
* Logistic Regression
* Decision Trees
* Random Forest
* Model comparison
* Confusion matrices
* ROC curves
* ROC-AUC
* Feature importance
* Model persistence
* Making predictions on new data

## Limitations

* The dataset is relatively small.
* The reported evaluation is based on a single held-out test set.
* The model has not been clinically validated.
* Performance on this dataset does not guarantee similar performance on other populations or real-world clinical data.

## Disclaimer

This project is developed for **educational and machine learning practice purposes only**.

The predictions generated by this model should **not** be considered medical advice, diagnosis, or a substitute for professional medical evaluation.
