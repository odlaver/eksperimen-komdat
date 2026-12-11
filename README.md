# Network intrusion classification on NSL-KDD

A Python script that classifies network traffic in the NSL-KDD dataset as normal or attack, and compares Random Forest, AdaBoost and Gradient Boosting.

## What the script does

- Loads `KDDTrain+.arff` and `KDDTest+.arff`
- Encodes categorical columns, scales the features and keeps the 20 best by mutual information
- Prints accuracy, precision, recall and F1-score for each model
- Plots the confusion matrix, ROC curve and feature importance for Random Forest

## Run

Run from the repository root, since the data files are read from the current folder.

```
pip install pandas numpy matplotlib scikit-learn
python script.py
```

Close each plot window to move on to the next one.

## Built with

Python, pandas, NumPy, scikit-learn, Matplotlib.
