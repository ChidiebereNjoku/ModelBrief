import numpy as np

from ..base import REGRESSION_TASKS, BaseAdapter


class TensorFlowAdapter(BaseAdapter):
    def raw_predict(self, X):
        return np.asarray(self.model.predict(X, verbose=0))

    def predict_proba(self, X):
        z = self.raw_predict(X)
        if z.ndim == 1 or z.shape[-1] == 1:
            return z.reshape(-1)
        return z

    def predict(self, X):
        if self.task in REGRESSION_TASKS:
            z = self.raw_predict(X)
            return z.reshape(-1) if z.ndim > 1 and z.shape[-1] == 1 else z
        p = self.predict_proba(X)
        return (p >= 0.5).astype(int) if p.ndim == 1 else p.argmax(axis=1)
