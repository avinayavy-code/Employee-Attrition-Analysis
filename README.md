# Employee Attrition Analysis – AI-Powered HR Analytics System

## Project Overview
Employee Attrition Analysis is a Machine Learning project that analyses employee data and predicts whether an employee may stay or leave an organization.

The project helps understand employee attrition patterns using data analysis, visualizations and machine learning.

## Live Demo
[Open Employee Attrition Analysis](https://employee-attrition-analysis-jgc4gazuikmgfescwzveeb.streamlit.app/)

## Technologies Used
- Python
- Pandas
- Matplotlib
- Scikit-learn
- Streamlit
- Joblib

## Dataset
IBM HR Analytics Employee Attrition & Performance dataset from Kaggle.

- Total employees: 1,470
- Total features: 35
- Employees who left: 237
- Employees who stayed: 1,233

## Project Features
1. Data loading and cleaning.
2. Overall employee attrition analysis.
3. Department-wise attrition analysis.
4. Job role-wise attrition analysis.
5. Data preprocessing.
6. Machine Learning model training using Logistic Regression.
7. Model evaluation.
8. Employee attrition prediction.
9. Interactive Streamlit web application.

## Project Structure
```text
Employee_Attrition_Analysis/
│
├── Dataset/
│   └── employee_dataset.csv
│
├── analysis/
│   ├── data_loading.py
│   ├── data_cleaning.py
│   ├── attrition_analysis.py
│   ├── department_analysis.py
│   ├── jobrole_analysis.py
│   └── visualization.py
│
├── Models/
│   ├── data_preprocessing.py
│   ├── data_splitting.py
│   ├── train_model.py
│   ├── evaluate_model.py
│   ├── predict.py
│   └── attrition_model.pkl
│
├── Main.py
├── app.py
├── requirements.txt
└── README.md
```

## How to Run the Project

### 1. Clone the repository
```bash
git clone https://github.com/avinayavy-code/Employee-Attrition-Analysis.git
```

### 2. Open the project folder
```bash
cd Employee-Attrition-Analysis
```

### 3. Install required libraries
```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit application
```bash
python -m streamlit run app.py
```

## Machine Learning Model
The project uses Logistic Regression to predict employee attrition.

The model uses employee information to estimate the probability of an employee staying or leaving.

## Future Improvements
- Add more employee input fields.
- Improve model performance.
- Add interactive dashboards.
- Explore additional machine learning algorithms.

## Disclaimer
This is an educational project. Predictions are estimates and should not be used as the sole basis for real employee-related decisions.

## Author
**Vinay**

B.Tech – Computer Science and Data Science