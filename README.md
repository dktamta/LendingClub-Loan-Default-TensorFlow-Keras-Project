# 🏦 LendingClub Loan Default Prediction — TensorFlow Keras Project

> Predicting whether a borrower will repay their loan using a Deep Neural Network built with TensorFlow/Keras — trained on 396,000+ real LendingClub loan records.

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-D00000?style=for-the-badge&logo=keras&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen?style=for-the-badge)

---

## 📖 Overview

**LendingClub** is the world's largest peer-to-peer lending platform. Investors fund loans to real borrowers — but not every borrower pays back. A borrower who fails to repay is recorded as **Charged Off** — a direct financial loss for the investor.

> 💭 *"Given a borrower's financial history and loan details, can a Deep Neural Network predict whether they will fully repay their loan?"*

This project builds a **binary classifier** using TensorFlow/Keras on a subset of the [LendingClub Dataset from Kaggle](https://www.kaggle.com/wordsforthewise/lending-club) — covering the complete pipeline from raw messy data all the way to a trained and evaluated neural network.

---

## 📁 Project Structure

```
📦 LendingClub-Loan-Default-TensorFlow-Keras-Project
 ┣ 📓 LendingClub-Loan-Default-TensorFlow-Keras-Project.ipynb   # Main notebook
 ┣ 📄 lending_club_loan_two.csv                                  # Loan dataset
 ┣ 📄 lending_club_info.csv                                      # Feature descriptions
 ┣ 💾 full_data_project_model.h5                                 # Saved Keras model
 ┣ 🖼️ images/                                                    # Plots used in this README
 ┗ 📘 README.md                                                  # Project overview
```

---

## 🎯 Objective

| Goal | Description |
|------|-------------|
| 🔍 Explore | Understand loan distributions, grade patterns and feature correlations |
| 🧹 Clean | Handle missing data and remove redundant/leaky features |
| 🔧 Engineer | Extract zip codes, convert timestamps, encode 10+ categorical columns |
| 🤖 Model | Build and train a 4-layer Neural Network with Dropout regularization |
| 📊 Evaluate | Monitor training loss and measure classification performance |
| 🔮 Predict | Apply the trained model to a brand new unseen customer |

---

## 🗂️ Dataset

396,000+ LendingClub loans with 27 features:

| Column | Description |
|--------|-------------|
| `loan_amnt` | Loan amount applied for ($) |
| `term` | Repayment period — 36 or 60 months |
| `int_rate` | Interest rate on the loan |
| `installment` | Monthly payment if the loan is funded |
| `grade` / `sub_grade` | LendingClub credit risk grade |
| `emp_length` | Borrower employment length in years |
| `home_ownership` | RENT / OWN / MORTGAGE / OTHER |
| `annual_inc` | Self-reported annual income |
| 🎯 `loan_status` | **Target** — Fully Paid or Charged Off |
| `dti` | Debt-to-income ratio |
| `mort_acc` | Number of mortgage accounts |
| `pub_rec_bankruptcies` | Number of public bankruptcy records |

---

## 🧠 Skills Used

- 🐍 Python
- 🐼 Pandas & NumPy — data manipulation & feature engineering
- 📊 Matplotlib & Seaborn — data visualization
- 🧹 Data Cleaning — smart missing value handling, outlier detection
- 🔧 Feature Engineering — zip code extraction, timestamp conversion, smart imputation
- 🔢 Scikit-learn — MinMaxScaler, train/test split, classification metrics
- 🤖 TensorFlow / Keras — Sequential Neural Network with Dense & Dropout layers
- 🧮 Model evaluation — Loss curves, Confusion Matrix, Precision, Recall, F1-score
- 📓 Jupyter Notebook

---

## 🚀 Project Workflow

```
📥 Load Data → 🔎 EDA → 🧹 Clean & Engineer → 🔢 Encode → ✂️ Split → ⚖️ Normalize → 🤖 Neural Net → 🏋️ Train → 📏 Evaluate → 🔮 Predict
```

---

## 🔎 Section 1: Exploratory Data Analysis

### 📊 Loan Status Distribution
How many loans are Fully Paid vs Charged Off? This shows us the class imbalance we're dealing with.

![Loan Status Count](images/loanstatus_distr.png)

### 💵 Loan Amount Distribution
What does the spread of loan amounts look like across all borrowers?

![Loan Amount Histogram](images/loan_amount_hist.png)

### 🌡️ Feature Correlation Heatmap
How do all numeric features relate to each other? Near-perfect correlations signal redundant features we can drop.

![Correlation Heatmap](images/heatmap.png)

### 🔗 Installment vs Loan Amount
Near-perfect correlation — the monthly installment is calculated directly from the loan amount, making one redundant.

![Installment Scatter](images/installment_scatterplot.png)

### 📦 Loan Amount by Loan Status
Do borrowers who default tend to borrow more?

![Loan Amount Boxplot](images/loan_amount_boxplot.png)

### 🔠 Loan Count per Grade
How do charge-off rates vary across LendingClub's risk grades A through G?

![Grade Count](images/grade_count.png)

### 📋 Loan Count per Sub-Grade (All)
Every subgrade from A1 to G5 — a complete picture of volume across the risk spectrum.

![Subgrade Count](images/subgrade_count.png)

### 🔴 Loan Status per Sub-Grade
The same plot split by loan status — F and G subgrades clearly have the highest charge-off rates.

![Subgrade Status](images/subgrade_loanstatus.png)

### 🚨 F & G Sub-Grades Isolated
Zooming into the riskiest grades to confirm the pattern.

![F and G Subgrades](images/fg_subgrade.png)

### 📈 Feature Correlation with Loan Repaid
Which features most strongly predict whether a loan gets repaid? Interest rate has the strongest negative correlation.

![Correlation with Loan Repaid](images/feature_correlation.png)

### 👷 Loan Count per Employment Length
Distribution of loan volume across employment length categories.

![Employment Length Count](images/loan_emplength.png)

### 👷 Loan Status per Employment Length
Split by loan status — does employment length actually affect repayment rates?

![Employment Length by Status](images/loan_status_emplength.png)

### 📉 Charge-Off Rate per Employment Length
The real answer — charge-off rates are nearly **identical** across all employment lengths, confirming this feature adds no predictive value and should be dropped.

![Charge Off Rate](images/chargeoff.png)

---

## 🧹 Section 2: Preprocessing Summary

| Feature | Action | Reason |
|---------|--------|--------|
| `emp_title` | ❌ Dropped | 173,000+ unique values — not encodable |
| `emp_length` | ❌ Dropped | Charge-off rate identical across all lengths |
| `title` | ❌ Dropped | Duplicate of `purpose` column |
| `grade` | ❌ Dropped | Already captured by `sub_grade` |
| `issue_d` | ❌ Dropped | ⚠️ **Data leakage** — wouldn't exist before loan approval |
| `mort_acc` | 🔧 Smart fill | Filled with mean `mort_acc` per `total_acc` group |
| `revol_util`, `pub_rec_bankruptcies` | 🗑️ Rows dropped | Less than 0.5% missing — safe to remove |
| `earliest_cr_line` | 🔧 Year extracted | Date string converted to numeric year |
| `address` | 🔧 Zip extracted | Last 5 characters used as zip code feature |
| `home_ownership` | 🔧 Consolidated | NONE & ANY merged into OTHER before encoding |
| All remaining categoricals | 🔢 One-hot encoded | `get_dummies` with `drop_first=True` |

---

## 🤖 Neural Network Architecture

```
Input (78 features)
        ↓
Dense(78, relu)  →  Dropout(0.2)
        ↓
Dense(39, relu)  →  Dropout(0.2)
        ↓
Dense(19, relu)  →  Dropout(0.2)
        ↓
Dense(1, sigmoid)
        ↓
Output: Probability of Loan Repayment
```

| Setting | Value |
|---------|-------|
| Loss function | Binary Cross-Entropy |
| Optimizer | Adam |
| Epochs | 25 |
| Batch size | 256 |
| Regularization | Dropout 20% per layer |
| Output activation | Sigmoid |

---

## 📊 Section 3: Model Evaluation

### 📉 Training vs Validation Loss
Both curves drop together and stay close — the model is learning well without overfitting.

![Loss Curve](images/training_validationloss.png)

### 🗺️ Confusion Matrix

![Confusion Matrix](images/confusion_matrix.png)

### 📋 Classification Report

| Metric | Charged Off (0) | Fully Paid (1) |
|--------|:--------------:|:--------------:|
| Precision | 0.88 | 0.88 |
| Recall | 0.47 | 0.98 |
| F1-score | 0.61 | 0.93 |

**Overall Accuracy: 88%**

> The model is very strong at identifying Fully Paid loans (recall: 0.98) but weaker at catching Charged Off loans (recall: 0.47) — a common challenge with imbalanced datasets where defaulters are the minority class.

---

## 💡 Conclusion

We built a complete end-to-end deep learning pipeline for real-world loan default prediction.

🏆 **Key takeaways:**
- Feature engineering and preprocessing contributed as much to model quality as the neural network architecture itself
- The smart `mort_acc` imputation (groupby fill by `total_acc`) is far more accurate than a naive global mean
- Catching the `issue_d` **data leakage** early is the kind of detail that separates strong data scientists from beginners
- Class imbalance (more Fully Paid than Charged Off loans) directly impacts recall on the minority class — something to address in future iterations with oversampling or class weighting

---

## 📦 How to Run This Project

```bash
# Clone the repo
git clone https://github.com/dktamta/LendingClub-Loan-Default-TensorFlow-Keras-Project.git
cd LendingClub-Loan-Default-TensorFlow-Keras-Project

# Install dependencies
pip install pandas numpy matplotlib seaborn scikit-learn tensorflow jupyter

# Launch the notebook
jupyter notebook LendingClub-Loan-Default-TensorFlow-Keras-Project.ipynb
```

> ⚠️ Training on the full 396k rows takes time on CPU. Uncomment the `.sample(frac=0.1)` line in the notebook to train on 10% of data for faster results.

---

## 🌟 What I Learned

- 🧹 Real-world data cleaning across 396k rows and 27 messy features
- 🔧 Advanced feature engineering — smart imputation, zip code extraction, timestamp parsing
- ⚠️ Identifying and removing **data leakage** before modeling
- 🤖 Building a multi-layer Neural Network with Dropout using the TensorFlow Keras Sequential API
- 📏 Evaluating deep learning models using loss curves, confusion matrices and classification reports
- 🔮 Applying a trained model to predict on a brand new unseen customer

---

## 🙌 Acknowledgements

Dataset: [LendingClub Loan Data from Kaggle](https://www.kaggle.com/wordsforthewise/lending-club)

---

## 👤 Author

**Deepak Kumar Tamta**

🧑‍💻 Data Scientist

🔗 [LinkedIn](https://www.linkedin.com/in/deepak-tamta/)

🐙 [GitHub](https://github.com/dktamta/)

---
