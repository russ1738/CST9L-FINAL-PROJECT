# Enhancing Bank Customer Churn Prediction Using Logistic Regression and SMOTE-Based Class Balancing

## Try the prototype

Open the team's GitHub Pages site or download and extract this repository and open **index.html** in a browser. No Python installation or training is needed for the browser demo. [Access and publishing instructions](instructions.txt) include the GitHub Pages setup.

Click **Predict churn** with the sample profile. Logistic Regression with SMOTE should show **Retention predicted (0.308)**. Edit the profile and predict again to compare all six classifiers. Use fictional data only.

## Files

- `index.html` contains the form, trained parameters and browser prediction code. It works offline.
- `predict.js` implements scoring. `export_web.py` embeds that script and the trained models in the HTML.
- `app.py` runs the original local Python demo. `train.py` optionally trains the classifiers.
- `churn_results/` contains the compressed joblib bundle, split counts and two evaluation tables.

The browser version uses the same trained models as the Python prototype. GitHub Pages serves the exported HTML. It does not run Python. Only load model files you trust.

## Optional Python demo on Windows

Extract the ZIP and open the extracted folder containing `app.py` in VS Code. Use Python 3.12 or 3.13 (64-bit). In its terminal, run:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --only-binary=:all: -r requirements-trained.txt
.\.venv\Scripts\python.exe app.py
```

If you have Python 3.13 instead, substitute `py -3.13` in the first command. Open http://127.0.0.1:8000 in your browser. Keep the terminal running. Ctrl+C stops the server. The trained models are already included; no training is necessary to demonstrate the app. Enter fictional customer data only. The form shows all six model predictions and lets you select a primary model. It defaults to Logistic Regression trained on SMOTE-balanced data. No customer input is saved.

## Method

1. Select the ten predictor columns (exclude identifiers); stratify the original data 80/20 with seed 42.
2. Fit mean imputation and standardization on numeric training columns; encode Gender as Female=0, Male=1; one-hot encode Geography; impute binary/categorical fields using training modes. The full one-hot encoding, L-BFGS solver, C=1, and max_iter=1000 are implementation choices where the paper did not specify exact settings.
3. Apply ordinary SMOTE (k=5, seed 42) only to the transformed training partition. Train separate Logistic Regression (BCE with L2), Gini Decision Tree, and 100-tree Random Forest classifiers before and after SMOTE, using identical settings within each pair. No focal loss and no SMOTE at inference.
4. Evaluate on the untouched test partition using a fixed threshold of 0.50, including confusion matrix counts, accuracy, precision, recall, F1, ROC-AUC, and continuity-corrected McNemar comparisons. McNemar tests paired error-rate differences, not F1 improvements. Outputs are in `churn_results/`.

Training was newly performed using the supplied `Churn_Modelling.csv` under the pinned packages. The paper does not specify all preprocessing and hyperparameters or exact library versions, so this is a faithful methodological reconstruction, not an exact reproduction of the reported table. The newly computed metrics differ slightly (or more for tree models) from the original manuscript. The CSV is not bundled. No historical results were copied into the training output.

Ordinary SMOTE may interpolate encoded categorical values into fractional values. This is a limitation of the original approach; SMOTENC is not substituted here. No probability calibration is performed. The underlying Logistic Regression objective is unchanged, so this version does not address the instructor's request for an internal model-level enhancement. Educational demo only; not for real banking decisions.

## Optional retraining

Place `Churn_Modelling.csv` next to `train.py` and run:

```powershell
.\.venv\Scripts\python.exe train.py --csv Churn_Modelling.csv
```

This replaces the Python models and evaluation tables. To update the web version after retraining or editing predict.js, run the following from the project folder and upload the updated files together.

```powershell
.\.venv\Scripts\python.exe export_web.py
```

Keep the raw dataset and virtual environment out of the repository. The original CSV is needed only for retraining.
