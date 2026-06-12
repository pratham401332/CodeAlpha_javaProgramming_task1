# Credit Scoring Model

A standalone Java application that implements a **Logistic Regression** model from scratch to predict the creditworthiness of loan applicants. It includes data preprocessing (Feature Scaling), training, and evaluation metrics such as Accuracy, Precision, Recall, F1 score, and ROC-AUC.

---

## 📋 Features

- **Logistic Regression from Scratch:** Implementation of sigmoid function, gradient descent optimization, and prediction.
- **Feature Standardization:** Fit and transform functionality to normalize dataset features (Standard Scaler).
- **Data Split:** Randomly splits the dataset into training (75%) and testing (25%) subsets.
- **Rich Performance Metrics:** Outputs detailed performance metrics (Accuracy, Precision, Recall, F1, ROC-AUC, and Confusion Matrix) for both training and test datasets.

---

## 📂 Project Structure

```text
├── data/
│   └── credit_data.csv        # Sample dataset containing credit features and labels
├── src/
│   └── main/
│       └── java/
│           └── com/
│               └── codealpha/
│                   └── credit/
│                       └── CreditScoringModel.java # Main source code file
├── pom.xml                     # Maven project configuration file
├── RunProg.xml                 # XML configuration detailing run commands
└── README.md                   # Project documentation
```

---

## 🛠️ Prerequisites

To build and run this project, you need:
- **Java Development Kit (JDK) 17** or higher installed.
- Access to a command-line interface (e.g., PowerShell, Command Prompt, or terminal).

---

## 🚀 How to Run the Project

Follow these simple steps to compile and execute the application:

### Step 1: Open Terminal
Navigate to the root directory of the project:
```bash
cd c:\CodeAlpha_javaProgramming_task1
```

### Step 2: Compile the Java Program
Compile the main Java source file into the `out` directory:
```bash
javac -d out src\main\java\com\codealpha\credit\CreditScoringModel.java
```

### Step 3: Run the Application
Execute the compiled class by providing the sample dataset path:
```bash
java -cp out com.codealpha.credit.CreditScoringModel data/credit_data.csv
```

> [!TIP]
> You can also run the application with a custom dataset by replacing `data/credit_data.csv` with the path to your CSV file. The CSV file should follow the same header structure:
> `income, debts, payment_history, credit_utilization, missed_payments, label`

---

## 📊 Sample Output

Upon execution, the model will output the evaluation results:

```text
=== Model performance ===
--- Training set ---
Accuracy : 1.000
Precision: 1.000
Recall   : 1.000
F1 score : 1.000
ROC-AUC  : 1.000
TP=11 TN=12 FP=0 FN=0

--- Test set ---
Accuracy : 0.875
Precision: 0.857
Recall   : 1.000
F1 score : 0.923
ROC-AUC  : 1.000
TP=6 TN=1 FP=1 FN=0
```

---

## 🧠 Dataset Description

The dataset file (`data/credit_data.csv`) contains the following attributes:
1. **income**: Annual income of the individual.
2. **debts**: Current total debts.
3. **payment_history**: History score of payments (e.g., scale of 1-10).
4. **credit_utilization**: Ratio of credit used relative to total limit.
5. **missed_payments**: Number of missed payments.
6. **label**: Creditworthiness target variable (`1` for low-risk/good credit, `0` for high-risk/poor credit).