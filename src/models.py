from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

def build_model(name,seed=42):
    if name=="ridge":
        return Ridge(alpha=1.0)
    if name=="random_forest":
        return RandomForestRegressor(
            n_estimators=300,max_depth=None,min_samples_leaf=2,
            n_jobs=-1,random_state=seed
        )
    if name=="xgboost":
        return XGBRegressor(
            n_estimators=500,max_depth=5,learning_rate=0.03,
            subsample=0.85,colsample_bytree=0.85,
            objective="reg:squarederror",n_jobs=-1,random_state=seed
        )
    raise ValueError(name)
