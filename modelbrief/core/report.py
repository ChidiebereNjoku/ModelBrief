from __future__ import annotations

import base64, io

import numpy as np

from .context import ReportContext, DataSplit

from .detector import detect_adapter, detect_task

from .result import ReportResult

from ..analysis.dataset import describe_dataset

from ..analysis.model import model_overview


class ModelBrief:
    def __init__(
        self,
        model,
        X_train=None,
        X_val=None,
        X_test=None,
        y_train=None,
        y_val=None,
        y_test=None,
        task=None,
        ai=False,
        feature_names=None,
        target_names=None,
        adapter=None,
        **options,
    ):

        # Automatically extract feature names from DataFrame columns
        if feature_names is None:
            X_for_names = X_test if X_test is not None else (X_val if X_val is not None else X_train)
            if hasattr(X_for_names, "columns"):
                feature_names = list(X_for_names.columns)

        self.context = ReportContext(
            model,
            DataSplit(X_train, y_train),
            DataSplit(X_val, y_val),
            DataSplit(X_test, y_test),
            task,
            feature_names,
            target_names,
            options=options,
        )

        self.adapter = adapter or detect_adapter(model, X_train if X_train is not None else X_test)
        self.ai = ai
        self._result = None

        #  print(
        #   "Selected adapter:",
        #   type(self.adapter).__name__,
        #   "| Model:",
        #   type(model).__module__,
        #   type(model).__name__,
        #  )

    def _split_analysis(self, name, split, task):

        if split.X is None:
            return None

        pred = np.asarray(self.adapter.predict(split.X))
        out = {"samples": len(pred)}

        y = None

        if split.y is not None and task not in ("image_segmentation", "segmentation"):
            from ..metrics.shapes import align_target

            y, pred = align_target(split.y, pred)

        if split.y is None:
            if task == "clustering":
                from ..metrics.clustering import clustering_metrics

                out.update(clustering_metrics(split.X, pred))
            else:
                out["predictions_generated"] = True

            return out

        if task in ("classification", "computer_vision", "nlp", "text_classification", "sentiment"):
            from ..metrics.classification import classification_metrics

            try:
                proba = self.adapter.predict_proba(split.X)
            except Exception:
                proba = None

            out.update(classification_metrics(y, pred, proba))

        elif task in ("time_series",):
            from ..metrics.time_series import time_series_metrics

            out.update(time_series_metrics(y, pred))

        elif task in ("anomaly_detection",):
            from ..metrics.anomaly_detection import anomaly_metrics

            out.update(anomaly_metrics(y, pred))

        elif task in ("image_segmentation", "segmentation"):
            from ..metrics.segmentation import segmentation_metrics

            out.update(segmentation_metrics(split.y, pred))

        else:
            from ..metrics.regression import regression_metrics

            out.update(regression_metrics(y, pred))

        return out

    def analyse(self, force=False):

        if self._result is not None and not force:
            return self._result

        c = self.context
        yref = c.train.y if c.train.y is not None else (c.test.y if c.test.y is not None else c.validation.y)
        task = detect_task(c.model, yref, c.task)
        self.adapter.task = task
        r = ReportResult(metadata={"task": task, "library_version": "0.2.2"})

        r.add("MODEL OVERVIEW", model_overview(c.model, self.adapter, task))
        r.add(
            "DATASET",
            {
                "train": describe_dataset(c.train.X, c.train.y),
                "validation": describe_dataset(c.validation.X, c.validation.y),
                "test": describe_dataset(c.test.X, c.test.y),
            },
        )
        r.add("TASK", {"detected_or_requested": task})
        r.add("PARAMETERS", self.adapter.parameters())

        fi, fi_method = self._feature_importance(r, task, c)

        perf = {}

        for name, split in (("train", c.train), ("validation", c.validation), ("test", c.test)):
            try:
                value = self._split_analysis(name, split, task)

                if value is not None:
                    perf[name] = value

            except Exception as e:
                r.warnings.append(f"{name} analysis skipped: {type(e).__name__}: {e}")

        r.add("MODEL PERFORMANCE", perf)

        cm = next(
            (
                v.get("confusion_matrix")
                for v in (perf.get("test", {}), perf.get("validation", {}), perf.get("train", {}))
                if "confusion_matrix" in v
            ),
            None,
        )
        r.add("CONFUSION MATRIX", {"available": cm is not None, "matrix": cm})

        r.add(
            "ERROR ANALYSIS",
            self._errors(
                task, c.test if c.test.X is not None else c.validation if c.validation.X is not None else c.train
            ),
        )

        self._figures(r, fi, cm, task, c, fi_method)

        if self.ai:
            from ..ai.providers.groq import GroqProvider

            from ..ai.explainer import explain

            from ..ai.recommender import recommend

            provider = GroqProvider()
            r.add("AI EXPLANATION", {"text": explain(r, provider)})
            r.recommendations.append(recommend(r, provider))

        self._result = r
        return r

    def _feature_importance(self, r, task, c):

        # Native importances (feature_importances_ / coef_) are used when the model has them.
        fi = self.adapter.feature_importance(c.feature_names)

        if fi is not None:
            r.add("FEATURE IMPORTANCE", {"available": True, "method": "native", "ranking": fi[:50]})
            return fi, "native"

        # Otherwise fall back to model-agnostic permutation importance on a labelled split.
        # It only calls predict, so the model is never refitted. Disable with permutation_importance=False.
        o = c.options
        split_name, split = next(
            (
                (n, s)
                for n, s in (("validation", c.validation), ("test", c.test), ("train", c.train))
                if s.X is not None and s.y is not None
            ),
            (None, None),
        )

        if o.get("permutation_importance", True) and split is not None:
            from ..analysis.permutation_importance import permutation_importance

            try:
                pi = permutation_importance(
                    self.adapter.predict,
                    split.X,
                    split.y,
                    task,
                    c.feature_names,
                    n_repeats=o.get("permutation_repeats", 5),
                    max_samples=o.get("permutation_max_samples", 2000),
                    max_features=o.get("permutation_max_features", 100),
                    random_state=o.get("random_state", 0),
                )

            except Exception as e:
                pi = None
                r.warnings.append(f"Permutation importance skipped: {type(e).__name__}: {e}")

            if pi:
                fi = pi.pop("ranking")
                r.add(
                    "FEATURE IMPORTANCE",
                    {"available": True, "method": "permutation", "ranking": fi[:50], "split": split_name, **pi},
                )
                return fi, "permutation"

        r.add("FEATURE IMPORTANCE", {"available": False, "ranking": []})
        return None, None

    def _errors(self, task, split):

        if split.X is None or split.y is None:
            return {"available": False}

        try:
            from ..metrics.shapes import align_target

            y, pred = align_target(split.y, np.asarray(self.adapter.predict(split.X)))

            if task in (
                "classification",
                "computer_vision",
                "nlp",
                "text_classification",
                "sentiment",
                "anomaly_detection",
            ):
                idx = np.flatnonzero(pred != y)[:25]
                return {
                    "available": True,
                    "error_count": int(np.sum(pred != y)),
                    "examples": [{"index": int(i), "actual": str(y[i]), "predicted": str(pred[i])} for i in idx],
                }

            err = np.abs(y - pred)
            idx = np.argsort(err.reshape(-1))[::-1][:25]
            return {
                "available": True,
                "mean_absolute_error": float(np.mean(err)),
                "largest": [
                    {
                        "index": int(i),
                        "actual": float(y.reshape(-1)[i]),
                        "predicted": float(pred.reshape(-1)[i]),
                        "absolute_error": float(err.reshape(-1)[i]),
                    }
                    for i in idx
                ],
            }

        except Exception as e:
            return {"available": False, "reason": str(e)}

    def _add_fig(self, r, fig, title):

        b = io.BytesIO()
        fig.savefig(b, format="png", dpi=130, bbox_inches="tight")
        r.figures.append({"title": title, "data": base64.b64encode(b.getvalue()).decode()})

        import matplotlib.pyplot as plt

        plt.close(fig)

    def _figures(self, r, fi, cm, task, c, fi_method=None):

        try:
            if fi:
                from ..visualization.feature_importance import plot_feature_importance

                title = "Permutation feature importance" if fi_method == "permutation" else "Feature importance"
                self._add_fig(r, plot_feature_importance(fi, title=title), title)

            if cm:
                from ..visualization.confusion_matrix import plot_confusion_matrix

                self._add_fig(r, plot_confusion_matrix(cm, c.target_names), "Confusion matrix")

            split = c.test if c.test.X is not None else c.validation

            if task in ("regression", "time_series") and split.X is not None and split.y is not None:
                from ..visualization.residuals import plot_residuals

                self._add_fig(r, plot_residuals(split.y, self.adapter.predict(split.X)), "Residuals")

        except Exception as e:
            r.warnings.append(f"Visualisation skipped: {e}")

    def data_drift(self, bins=10, plot=False):
        """Standalone data drift check between the training split and the
        validation/test split (train vs. test if both are given, otherwise
        train vs. validation).

        This is independent of analyse()/show()/html()/pdf(): it does not run
        or require the main report, and its result is never included in that
        report's sections or figures::

            report = ModelBrief(model, X_train=X_train, X_test=X_test)
            drift = report.data_drift()

        Returns ``{"available": True, "features": [...],
        "significant_shift_count": int}`` or
        ``{"available": False, "reason": str}``. Image-like input also gets
        ``"image_summary"`` and ``"note"`` keys (see modelbrief.metrics.drift).

        If ``plot=True`` and drift is available, the result also includes a
        ``"figure"`` key: a base64-encoded PNG of the per-feature drift chart.
        """
        result = self._compute_drift(self.context, bins=bins)

        if plot and result.get("available") and result.get("features"):
            from ..visualization.drift import plot_drift

            fig = plot_drift(result["features"])
            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=130, bbox_inches="tight")
            result = {**result, "figure": base64.b64encode(buf.getvalue()).decode()}

        return result

    def _compute_drift(self, c, bins=10):
        reference = c.train
        comparison = c.test if c.test.X is not None else c.validation

        if reference.X is None or comparison.X is None:
            return {"available": False, "reason": "requires both training data and a validation or test split"}

        try:
            from ..metrics.drift import dataset_drift

            return dataset_drift(reference.X, comparison.X, c.feature_names, bins=bins)
        except Exception as e:
            return {"available": False, "reason": f"{type(e).__name__}: {e}"}

    def show(self):

        from ..output.console import render_console

        return render_console(self.analyse())

    def html(self, path="modelbrief_report.html"):

        from ..output.html import render_html

        return render_html(self.analyse(), path)

    def pdf(self, path="modelbrief_report.pdf"):

        from ..output.pdf import render_pdf

        return render_pdf(self.analyse(), path)

    @property
    def result(self):
        return self.analyse()
