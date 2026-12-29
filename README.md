# Finding fraud in card payments

Which model ranks fraudulent card payments highest within a fixed review budget? On the last window, XGBoost and random forest could not be told apart by average precision, and XGBoost found **57 frauds in the first 100 reviews**.

![Precision and recall on the last payment window](figures/precision-recall.png)

Precision is the fraud share among flagged payments. Recall is the share of frauds found. The dotted line marks the fraud share in the final batch.

**This is a retrospective comparison.** An earlier notebook already scored the last window. The unweighted logistic comparison was added after that run. The window is no longer untouched.

Each model had four settings evaluated on three earlier forward windows. XGBoost stopped early using data inside each training window. Each selected configuration was refitted on the earlier pool and scored once on the last window.

Weighted XGBoost led validation with an average precision (AP), averaged over three windows, of **0.7815**. On the last window, weighted XGBoost scored **0.8001**, weighted random forest **0.8053** and weighted logistic regression **0.7612**. The paired 95% interval for XGBoost minus forest was **−0.0252 to 0.0139**. It includes zero, so **the two cannot be told apart** on this evidence.

Always predicting legitimate achieved 99.87% accuracy and caught 0 of 74 frauds.

### Manual review with weighted XGBoost

| Payments reviewed | Frauds caught | False alarms |
| ---: | ---: | ---: |
| 100 | 57 | 43 |
| 500 | 64 | 436 |
| 1,000 | 65 | 935 |

At 100 reviews, weighted random forest and weighted logistic regression each caught **59 frauds**.

These counts assume the entire batch is available for ranking. The paired bootstrap assumes independent rows and fixed models. The short historical period and anonymized features limit generalization. Newer data are needed for confirmation.

## Run

Run these commands from the project folder in your Python environment.

```sh
python -m pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=1200 --inplace EvaluatingFraudDetection.ipynb
python -m pytest
```

## Data and credits

Peter Kibet used the card-payment dataset by Dal Pozzolo, Caelen, Johnson and Bontempi. OpenML lists its licence as **Public**. Save the ARFF to `data/creditcard.arff` for offline execution. The notebook fetches the dataset from OpenML if the local file is missing. [Data setup](data/README.md)
