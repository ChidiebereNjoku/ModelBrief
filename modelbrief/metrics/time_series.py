import numpy as np

def _naive_scale(series,season):
 """Mean absolute error of the seasonal naive forecast y[t] = y[t - season]."""
 s=np.asarray(series,dtype=float).reshape(-1)
 if len(s)<=season: return None
 scale=float(np.mean(np.abs(s[season:]-s[:-season])))
 return scale if scale>1e-12 else None

def time_series_metrics(y,pred,y_train=None,season=1):
 """Regression metrics plus forecast metrics for values given in time order.

 ``mase`` divides the model's MAE by the MAE of the seasonal naive forecast
 (repeat the value from ``season`` steps earlier). The scale comes from
 ``y_train`` when it is given, as in Hyndman & Koehler (2006), and from the
 evaluated series otherwise. Below 1 the model beats the naive forecast.
 """
 from .regression import regression_metrics
 out=regression_metrics(y,pred); from .shapes import align_target; y,p=align_target(y,pred); nz=np.abs(y)>1e-12
 out["mape"]=float(np.mean(np.abs((y[nz]-p[nz])/y[nz]))*100) if nz.any() else None
 out["smape"]=float(np.mean(2*np.abs(p-y)/(np.abs(y)+np.abs(p)+1e-12))*100)
 source="train" if y_train is not None and _naive_scale(y_train,season) is not None else "evaluated"
 scale=_naive_scale(y_train if source=="train" else y,season)
 out["naive_mae"]=_naive_scale(y,season)
 out["mase"]=float(out["mae"]/scale) if scale else None
 out["mase_scale"]=source
 out["beats_naive"]=bool(out["mase"]<1) if out["mase"] is not None else None
 return out
