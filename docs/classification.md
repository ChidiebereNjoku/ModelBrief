# Classification

ModelBrief evaluates already-trained classification models by comparing their predictions with a supplied target. It supports scikit-learn-compatible classifiers, PyTorch and TensorFlow/Keras classifiers, and Transformers pipelines used for classification tasks.

When probability predictions are available, ModelBrief can include log loss and ROC AUC in the report. Classification reports also include weighted precision, recall, and F1 scores, accuracy, balanced accuracy, and a confusion matrix.

```python
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from modelbrief import ModelBrief

X, y = load_iris(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=1,
    stratify=y,
)

model = RandomForestClassifier(random_state=1).fit(X_train, y_train)

report = ModelBrief(
    model,
    X_train=X_train,
    y_train=y_train,
    X_test=X_test,
    y_test=y_test,
)
report.show()
```

For a complete runnable example, see [`examples/classification.py`](../examples/classification.py). Additional framework examples are available in [`examples/pytorch.py`](../examples/pytorch.py), [`examples/tensorflow_example.py`](../examples/tensorflow_example.py), and [`examples/nlp/text_classification.py`](../examples/nlp/text_classification.py).

## Optional validation threshold explorer

For a binary classifier with `classes_` and `predict_proba`, provide labeled
validation data and explicitly select the positive class:

```python
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from modelbrief import ModelBrief

X, y = make_classification(n_samples=200, random_state=1)
X_train, X_holdout, y_train, y_holdout = train_test_split(
    X, y, test_size=0.4, random_state=1, stratify=y
)
X_val, X_test, y_val, y_test = train_test_split(
    X_holdout, y_holdout, test_size=0.5, random_state=1, stratify=y_holdout
)
model = LogisticRegression().fit(X_train, y_train)
report = ModelBrief(model, X_val=X_val, y_val=y_val, X_test=X_test, y_test=y_test)
report.html("report.html", interactive=True, positive_label=1)
```

The standalone HTML includes a threshold slider, confusion matrix, precision,
recall, F1, specificity, and a precision–recall curve. The slider visits each
distinct validation probability as well as 0, 0.5, and 1; scores equal to the
threshold are classified as positive. Undefined metrics are shown as N/A.
Threshold metrics use probabilities and can differ from `model.predict()`.

Choose the threshold on validation data and reserve test data for final
evaluation. The interactive report embeds distinct probabilities and aggregate
confusion counts, which can disclose information about validation data. No
interactive data is embedded by default.
