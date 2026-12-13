# Student Marks and Pass/Fail Prediction

## Project Overview
This project uses Machine Learning to predict student exam marks and classify students as Pass or Fail.

It uses Linear Regression for marks prediction and Logistic Regression for Pass/Fail classification.

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn

## Project Structure
```text
Student_Marks_Prediction/
│
├── src/
│   └── student_prediction.py
│
├── outputs/
│   └── charts/
│
├── requirements.txt
└── README.md
```

## Project Modules

### 1. Student Marks Prediction
- Creates a student dataset.
- Inspects and cleans the data.
- Uses Linear Regression to predict exam marks.
- Evaluates the model using MAE, MSE, RMSE and R2 Score.

### 2. Data Visualization
- Displays actual student marks.
- Plots the Linear Regression line.
- Saves the chart in the outputs/charts folder.

### 3. Pass/Fail Prediction
- Uses study hours, attendance and previous marks.
- Applies StandardScaler.
- Uses Logistic Regression to predict Pass or Fail.
- Evaluates the model using accuracy, confusion matrix and classification report.

### 4. Classification Mistakes
- Explains False Positive.
- Explains False Negative.

## How to Run

1. Install the required libraries:

```bash
pip install -r requirements.txt
```

2. Run the Python file:

```bash
python src/student_prediction.py
```

3. View the generated chart inside:

```text
outputs/charts/
```

## Output
- Predicted exam marks.
- Model evaluation results.
- Pass/Fail predictions.
- Classification evaluation.
- Student marks visualization chart.

## Conclusion
This project demonstrates how Linear Regression and Logistic Regression can be used for student performance prediction and classification.