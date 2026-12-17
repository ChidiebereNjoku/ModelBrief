import base64
import io
import re

import pytest
from PIL import Image
from pypdf import PdfReader
from sklearn.cluster import KMeans
from sklearn.datasets import load_iris, make_classification, make_regression
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.utils import shuffle

from modelbrief import ModelBrief


def test_classification_outputs(tmp_path):
 X,y=make_classification(n_samples=100,n_features=5,random_state=1); m=LogisticRegression().fit(X[:70],y[:70]); r=ModelBrief(m,X_train=X[:70],y_train=y[:70],X_val=X[70:85],y_val=y[70:85],X_test=X[85:],y_test=y[85:])
 assert "MODEL OVERVIEW" in r.show(); assert r.html(tmp_path/"r.html").exists(); assert r.pdf(tmp_path/"r.pdf").exists()
def test_regression():
 X,y=make_regression(n_samples=60,n_features=4,random_state=1); m=LinearRegression().fit(X[:40],y[:40]); result=ModelBrief(m,X_test=X[40:],y_test=y[40:]).analyse(); assert result.metadata["task"]=="regression"


def test_string_labels_and_sparse_validation_report(tmp_path):
 import numpy as np
 from scipy.sparse import csr_matrix
 from sklearn.metrics import confusion_matrix

 X, y = make_classification(n_samples=100, n_features=5, random_state=5)
 labels = np.where(y == 1, "yes", "no")
 model = LogisticRegression().fit(X[:60], labels[:60])
 report = ModelBrief(
  model, X_train=X[:60], y_train=labels[:60],
  X_val=csr_matrix(X[60:80]), y_val=labels[60:80],
  X_test=X[80:], y_test=labels[80:],
 )
 page = report.html(tmp_path / "classification.html").read_text()

 expected = confusion_matrix(labels[80:], model.predict(X[80:])).tolist()
 assert "yes" in page and "no" in page
 assert report.result.section("MODEL PERFORMANCE").content["test"]["confusion_matrix"] == expected
 assert report.result.metadata["confusion_matrix_labels"]["test"] == ["no", "yes"]
 assert not report.result.warnings


def test_multiclass_and_regression_generate_usable_reports(tmp_path):
 from sklearn.datasets import load_iris
 from sklearn.model_selection import train_test_split

 X, y = load_iris(return_X_y=True)
 X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=3, stratify=y)
 classifier = LogisticRegression(max_iter=500).fit(X_train, y_train)
 classification = ModelBrief(classifier, X_train=X_train, y_train=y_train, X_test=X_test, y_test=y_test)
 page = classification.html(tmp_path / "multiclass.html").read_text()
 assert classification.result.metadata["confusion_matrix_labels"]["test"] == ["0", "1", "2"]
 assert "<h3>Confusion matrices</h3>" in page

 X, y = make_regression(n_samples=80, n_features=4, noise=3, random_state=4)
 model = LinearRegression().fit(X[:60], y[:60])
 regression = ModelBrief(model, X_train=X[:60], y_train=y[:60], X_test=X[60:], y_test=y[60:])
 page = regression.html(tmp_path / "regression.html").read_text()
 assert "RMSE" in page
 assert "<figcaption>Residuals</figcaption>" in page
 assert "<h2>Confusion matrix</h2>" in page
 assert "Confusion matrix is unavailable." in page
 assert regression.pdf(tmp_path / "regression.pdf").read_bytes().startswith(b"%PDF")


def test_pandas_dataframes_and_series(tmp_path):
 import pytest

 pd = pytest.importorskip("pandas")
 X, y = make_classification(n_samples=80, n_features=4, random_state=10)
 frame = pd.DataFrame(X, columns=["age", "income", "usage", "history"])
 target = pd.Series(y)
 model = LogisticRegression().fit(frame.iloc[:50], target.iloc[:50])
 report = ModelBrief(
  model, X_train=frame.iloc[:50], y_train=target.iloc[:50],
  X_val=frame.iloc[50:65], y_val=target.iloc[50:65],
  X_test=frame.iloc[65:], y_test=target.iloc[65:],
 )
 page = report.html(tmp_path / "dataframe.html").read_text()

 assert report.context.feature_names == ["age", "income", "usage", "history"]
 assert report.result.section("MODEL PERFORMANCE").content["test"]["samples"] == 15
 assert "income" in page and "DataFrame" in page
 assert not report.result.warnings


@pytest.mark.parametrize("task", ["classification", "multiclass", "regression", "time_series", "clustering"])
def test_real_model_metrics_and_feature_scores_survive_both_exports(tmp_path, task):
 if task == "classification":
  X, y = make_classification(n_samples=90, n_features=4, random_state=4)
  model = LogisticRegression().fit(X[:60], y[:60])
 elif task == "multiclass":
  X, y = shuffle(*load_iris(return_X_y=True), random_state=4)
  model = LogisticRegression(max_iter=500).fit(X[:60], y[:60])
 elif task == "clustering":
  X, _ = make_classification(n_samples=90, n_features=4, random_state=4)
  y = None
  model = KMeans(n_clusters=3, random_state=4, n_init=5).fit(X[:60])
 else:
  X, y = make_regression(n_samples=90, n_features=4, noise=3, random_state=4)
  model = LinearRegression().fit(X[:60], y[:60])
 report = ModelBrief(
  model, X_train=X[:60], y_train=y[:60] if y is not None else None,
  X_val=X[60:75], y_val=y[60:75] if y is not None else None,
  X_test=X[75:], y_test=y[75:] if y is not None else None,
  task="classification" if task == "multiclass" else task,
 )
 result = report.analyse()
 html = report.html(tmp_path / "report.html").read_text(encoding="utf-8")
 pdf = PdfReader(report.pdf(tmp_path / "report.pdf"))
 pdf_text = "".join("".join(page.extract_text().split()) for page in pdf.pages)
 performance = result.section("MODEL PERFORMANCE").content

 for metric, value in performance["train"].items():
  if not isinstance(value, (int, float)):
   continue
  row = re.search(
   rf'<tr><th scope="row"><span title="{re.escape(metric)}">.*?</tr>', html, re.DOTALL,
  )
  assert row is not None, metric
  expected = []
  for split in ("train", "validation", "test"):
   value = performance[split].get(metric)
   if value is None:
    break
   expected.append(str(value))
   assert re.search(
    rf'data-split="{split.capitalize()}">(?:<span class="number">)?'
    rf'{re.escape(str(value))}(?:</span>)?</td>', row.group(),
   )
  if len(expected) == 3:
   assert "".join(expected) in pdf_text, metric

 for split, labels in result.metadata.get("confusion_matrix_labels", {}).items():
  matrix = performance[split]["confusion_matrix"]
  for row_index, label in enumerate(labels):
   row = str(label).replace(" ", "") + "".join(
    str(value) + ("Correct" if row_index == column_index else "Misclassified")
    for column_index, value in enumerate(matrix[row_index])
   )
   assert row in pdf_text

 for name, value in result.section("FEATURE IMPORTANCE").content["ranking"]:
  assert str(name) in html and str(value) in html
  assert str(name).replace(" ", "") in pdf_text and str(value) in pdf_text

 for split in result.section("DATASET").content.values():
  for key, value in split.items():
   if key == "available":
    assert ("Available" if value else "Unavailable") in html
    assert ("Available" if value else "Unavailable") in pdf_text
   else:
    expected = ",".join(str(item) for item in value) if isinstance(value, tuple) else str(value)
    assert expected.replace(" ", "") in pdf_text

 for value in result.section("MODEL OVERVIEW").content["parameters"].values():
  assert str(value).replace(" ", "") in pdf_text

 errors = result.section("ERROR ANALYSIS").content
 for key in ("examples", "largest"):
  for example in errors.get(key, []):
   assert "".join(str(value).replace(" ", "") for value in example.values()) in pdf_text
   for value in example.values():
    assert str(value) in html

 expected_charts = {
  "classification": {"Feature importance", "Confusion matrix"},
  "multiclass": {"Feature importance", "Confusion matrix"},
  "regression": {"Feature importance", "Residuals"},
  "time_series": {"Feature importance", "Residuals"},
  "clustering": set(),
 }[task]
 assert {figure["title"] for figure in result.figures} == expected_charts
 retained_charts = {"Residuals"} & expected_charts
 for figure in result.figures:
  assert (figure["data"] in html) == (figure["title"] in retained_charts)
  assert (f'<figcaption>{figure["title"]}</figcaption>' in html) == (figure["title"] in retained_charts)
 pdf_images = [image for page in pdf.pages for image in page.images]
 assert len(pdf_images) == len(retained_charts)
 rendered_images = {(image.image.size, image.image.convert("RGB").tobytes()) for image in pdf_images}
 for figure in result.figures:
  with Image.open(io.BytesIO(base64.b64decode(figure["data"]))) as original:
   assert ((original.size, original.convert("RGB").tobytes()) in rendered_images) == (
    figure["title"] in retained_charts
   )
 for title in retained_charts:
  assert title.replace(" ", "") in pdf_text
