import numpy as np

def window_to_tabular(X, feature_names):
    last=X[:,-1,:]
    mean=X.mean(axis=1)
    std=X.std(axis=1)
    min_=X.min(axis=1)
    max_=X.max(axis=1)
    slope=X[:,-1,:]-X[:,0,:]
    arrays=[last,mean,std,min_,max_,slope]
    names=[]
    stats=["last","mean","std","min","max","slope"]
    for stat in stats:
        names += [f"{stat}_{c}" for c in feature_names]
    return np.concatenate(arrays,axis=1), names
