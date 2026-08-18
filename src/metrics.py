import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def nasa_score(y_true,y_pred):
    error=np.asarray(y_pred)-np.asarray(y_true)
    score=np.where(error<0,np.exp(-error/13.0)-1,np.exp(error/10.0)-1)
    return float(score.sum())

def regression_metrics(y_true,y_pred):
    return {
        "rmse":float(np.sqrt(mean_squared_error(y_true,y_pred))),
        "mae":float(mean_absolute_error(y_true,y_pred)),
        "r2":float(r2_score(y_true,y_pred)),
        "nasa_score":nasa_score(y_true,y_pred)
    }
