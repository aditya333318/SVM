#Bank Marketing Classification with SVM and Other Classifiers


📌 Overview
This project compares multiple classification algorithms to predict whether a client will subscribe to a term deposit (binary target y) based on direct marketing campaign data. The goal is to evaluate model performance, handle class imbalance, and optimize hyperparameters using GridSearchCV.

📊 Dataset
Source: UCI Machine Learning Repository – Bank Marketing (modified)

Records: 41,188 | Features: 21 (mixed numeric/categorical) | Target: y (yes/no)

Missing values: None | Duplicates: 12 (retained)

Key features: age, job, education, contact, duration, economic indicators (euribor3m, etc.)

🛠️ Methodology
Preprocessing

Manual ordinal mapping for education, month, day_of_week

LabelEncoder for remaining object columns → all numeric

Train/Test Split

80% training, 20% testing (32,950 / 8,238) with random_state=6712

Models Evaluated

Logistic Regression, Decision Tree, Random Forest, KNN, SVM (RBF, linear, poly, sigmoid)

All with class_weight='balanced' to address imbalance

Hyperparameter Tuning

GridSearchCV for Decision Tree (criterion, max_depth, min_samples_split) and SVM (kernel)

Cross-Validation

10‑fold and 1000‑fold CV to assess stability (mean accuracy ~89%)

📈 Results
Model	Accuracy	Precision (class 1)	Recall (class 1)	F1‑score (class 1)
Logistic Regression	0.84	0.40	0.83	0.54
Decision Tree	0.89	0.49	0.47	0.48
Random Forest	0.91	0.64	0.45	0.53
KNN	0.90	0.56	0.47	0.51
SVM (RBF)	0.84	0.39	0.84	0.54
SVM (linear)	0.85	0.41	0.74	0.52
SVM (poly)	0.84	0.39	0.84	0.53
SVM (sigmoid)	0.79	0.29	0.60	0.39
Best Parameters (GridSearch)

Decision Tree: criterion='entropy', max_depth=7, min_samples_split=50

SVM: kernel='linear'

🔍 Conclusion
Random Forest achieves the highest overall accuracy (91%) and best f1‑score for the minority class (0.53).

Linear SVM is the best among SVM variants (85% accuracy).

Class imbalance remains a challenge – precision for the positive class is generally low, while recall varies.

Cross‑validation confirms model stability around 89% accuracy.

🧰 Requirements
Python 3.7+

Libraries: pandas, numpy, scikit-learn
Install with: pip install pandas numpy scikit-learn

🚀 Usage
Place the dataset (svmfile.csv) in the same directory as the notebook.

Run the Jupyter notebook cell by cell to reproduce the analysis.

Modify model parameters or try additional classifiers as needed.

Note: The dataset is available from the UCI Machine Learning Repository.

