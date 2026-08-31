# Credit Card Fraud Detection

A machine learning project for detecting fraudulent credit card transactions in a highly imbalanced dataset.

This project explores different modeling and resampling techniques to improve fraud detection performance while balancing the trade-off between identifying fraudulent transactions and minimizing false alarms.

## Project Objective

The goal of this project is to build machine learning models that can accurately identify fraudulent credit card transactions.

Fraud detection is a challenging classification problem because fraudulent transactions are extremely rare compared with legitimate transactions. Therefore, this project places particular emphasis on:

* Handling severe class imbalance
* Selecting appropriate evaluation metrics
* Comparing different resampling strategies
* Tuning model hyperparameters
* Optimizing the classification threshold for fraud detection

## Business Context

Credit card fraud can have a significant impact on financial institutions.

It may result in:

* Direct financial losses
* Reduced customer trust and credibility
* Higher operational costs
* More manual transaction reviews
* Chargebacks and fraud-related fees

As digital payments continue to grow, fraud detection systems increasingly rely on machine learning to identify suspicious transactions proactively and reduce the burden of manual monitoring.

## Dataset

The dataset contains credit card transactions made by European cardholders over two days in September 2013.

### Dataset Statistics

* Total transactions: **284,807**
* Fraudulent transactions: **492**
* Fraud rate: **0.172%**

The dataset is therefore highly imbalanced, with fraudulent transactions representing only a very small fraction of all observations.

## Features

The dataset contains the following variables:

| Feature    | Description                                           |
| ---------- | ----------------------------------------------------- |
| `Time`     | Number of seconds elapsed since the first transaction |
| `Amount`   | Transaction amount                                    |
| `V1`–`V28` | PCA-transformed numerical features                    |
| `Class`    | Target variable: `1 = Fraud`, `0 = Non-Fraud`         |

Most original features were transformed using Principal Component Analysis (PCA) to preserve customer confidentiality.

## Project Workflow

### 1. Data Understanding

The first step is to inspect the dataset, understand its structure, identify the target variable, and determine which features should be used for modeling.

Key activities include:

* Dataset inspection
* Missing-value checks
* Feature distribution analysis
* Class distribution analysis

### 2. Exploratory Data Analysis

Exploratory Data Analysis is performed to better understand the characteristics of fraudulent and non-fraudulent transactions.

The analysis includes:

* Univariate analysis
* Bivariate analysis
* Fraud versus non-fraud distributions
* Transaction amount analysis
* Skewness detection

Special attention is given to the `Amount` feature because transaction amounts can be highly skewed.

Since `V1`–`V28` are PCA-transformed components, additional standardization of these features is generally not required.

### 3. Train/Test Split and Cross-Validation

The dataset is divided into training and testing sets so that model performance can be evaluated on unseen observations.

Because fraud cases are rare, **Stratified K-Fold Cross-Validation** is used to preserve the fraud/non-fraud ratio across folds.

This helps ensure that minority-class observations are represented consistently during model validation.

### 4. Handling Class Imbalance

Several strategies are explored to address the severe class imbalance.

Models are evaluated using:

* Original imbalanced data
* Random Oversampling
* SMOTE
* ADASYN

These approaches allow us to compare whether synthetic or duplicated minority-class examples improve fraud detection performance.

### 5. Model Building

Multiple machine learning models are trained and compared.

The modeling process includes:

* Model training
* Cross-validation
* Hyperparameter tuning
* Resampling strategy comparison
* Performance evaluation

The objective is not simply to maximize overall accuracy, since accuracy can be misleading when more than 99% of the transactions are legitimate.

## Evaluation Metrics

For highly imbalanced fraud detection problems, conventional accuracy is not sufficient.

The project therefore focuses on metrics that better reflect minority-class performance.

### Primary Metrics

* **PR-AUC / Average Precision**
* **Recall**
* **Precision**
* **F1-Score**
* **Confusion Matrix**

PR-AUC is particularly useful because it focuses on the model's performance on the positive class, which in this case represents fraudulent transactions.

### Threshold Optimization

The default classification threshold of `0.5` may not always be appropriate for fraud detection.

Threshold tuning is therefore considered to achieve a better balance between:

* Detecting more fraudulent transactions
* Reducing false positives
* Managing the operational cost of transaction reviews

The optimal threshold depends on the specific business objective and the relative cost of false negatives versus false positives.

## Key Challenge: Class Imbalance

Fraudulent transactions represent only approximately:

```text
0.172%
```

of the dataset.

This means that a model predicting every transaction as legitimate could achieve more than 99% accuracy while detecting no fraud at all.

For this reason, model selection in this project is based primarily on minority-class detection performance rather than overall accuracy.

## Technologies

The project is implemented in Python using common machine learning and data analysis libraries, including:

```text
Python
NumPy
Pandas
Matplotlib
Seaborn
Scikit-learn
Imbalanced-learn
```

## Repository Structure

A typical project structure is:

```text
Credit_card_fraud_detection/
│
├── README.md
├── Credit_Card_Fraud_Detection.ipynb
├── requirements.txt
└── data/
```

The exact structure may vary depending on the final implementation.

## How to Run

Clone the repository:

```bash
git clone https://github.com/coachjimmyha/Credit_card_fraud_detection.git
```

Move into the project directory:

```bash
cd Credit_card_fraud_detection
```

Install the required Python packages:

```bash
pip install -r requirements.txt
```

Then open the Jupyter Notebook:

```bash
jupyter notebook
```

and run the project notebook step by step.

## Key Learning Outcomes

This project demonstrates several important concepts in applied machine learning:

* Working with highly imbalanced datasets
* Selecting appropriate classification metrics
* Applying oversampling techniques
* Using SMOTE and ADASYN
* Performing stratified cross-validation
* Hyperparameter tuning
* Comparing machine learning models
* Evaluating precision-recall trade-offs
* Optimizing classification thresholds based on business objectives

## Author

**Truc Ha**

Machine Learning & Artificial Intelligence Project

## Disclaimer

This project is intended for educational and machine learning practice purposes.

The dataset contains anonymized and PCA-transformed variables, so the resulting model should not be interpreted as a production-ready banking fraud detection system without additional validation, monitoring, security controls, and business-specific cost analysis.
