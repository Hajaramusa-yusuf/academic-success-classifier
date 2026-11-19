# Academic Success Classifier

A machine learning project that explores student academic performance and classifies final outcomes as **Graduate** or **Dropout**. The project also examines possible differences in dropout detection across gender groups.

## Project overview

The dataset contains **4,424 student records** and **37 columns**, including academic, demographic, and socioeconomic information. The original `Target` variable contains three categories: Graduate (2,209), Dropout (1,421), and Enrolled (794). This analysis focuses on the **3,630 students with known final outcomes**, excluding currently enrolled students.

### Project objectives

- Explore academic indicators associated with graduation and dropout.
- Build and evaluate classification models using selected student attributes.
- Compare Logistic Regression with Gradient Boosting.
- Examine whether dropout detection recall differs by gender.

## Repository files

- `Academic_Success_Classifier.ipynb`: complete exploratory analysis, training, evaluation, visualizations, and fairness analysis.
- `data.csv`: semicolon-delimited student dataset used by the notebook.
- `requirements.txt`: Python package dependencies.

## Features used for modeling

1. Admission grade
2. Age at enrollment
3. Curricular units 1st sem (grade)
4. Curricular units 1st sem (approved)
5. Curricular units 2nd sem (grade)
6. Curricular units 2nd sem (approved)

Gender is **not** used as a training feature. It is used later to compare subgroup performance.

## Methods

The notebook uses a stratified 80/20 train-test split (`random_state=42`). For Logistic Regression, `StandardScaler` is fit on training data and subsequently applied to test data to prevent test-set leakage. Gradient Boosting is trained on the unscaled feature values. Performance is assessed using accuracy, precision, recall, F1 score, and confusion matrices. The notebook also visualizes the Gradient Boosting confusion matrix and ROC curve.

## Results

| Model | Test accuracy |
| --- | ---: |
| Logistic Regression | 86.09% |
| Gradient Boosting | **87.47%** |

The Gradient Boosting model obtained a dropout recall of approximately **77.82%** (221 correctly identified out of 284 actual dropouts in the test set).

### Gender-group dropout recall

| Group | Actual dropouts | Correctly identified | Missed | Dropout recall |
| --- | ---: | ---: | ---: | ---: |
| Female (coded 0) | 139 | 99 | 40 | 71.22% |
| Male (coded 1) | 145 | 122 | 23 | 84.14% |

The observed difference is **12.92 percentage points**. This is an exploratory fairness finding, not proof of statistically significant discrimination or causation. Excluding gender from model training does not, by itself, ensure equal performance across groups.

## How to run

1. Download or clone this repository.
2. Use Python 3.10 or later and install dependencies:

   ```bash
   python -m pip install -r requirements.txt
   ```

3. Launch Jupyter Notebook:

   ```bash
   jupyter notebook
   ```

4. Open `Academic_Success_Classifier.ipynb` and run the cells in order.

**Important:** Keep `data.csv` in the same directory as the notebook. The notebook reads the file using `pd.read_csv("data.csv", sep=";")`.

## Limitations and future work

- Results apply to students with recorded final outcomes and should not be generalized to currently enrolled students without further evaluation.
- Second-semester performance variables are used, so this is not an enrollment-time early-warning model.
- Future work could test calibration, evaluate uncertainty in subgroup recall differences, and compare performance on other datasets.

## Data attribution

The dataset matches the structure of the public **Predict Students' Dropout and Academic Success** dataset from the UCI Machine Learning Repository. Refer to the original dataset page for authoritative provenance, citation, and license information: https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success

## Project status

Final academic machine learning classification project, with results reported from the provided notebook.