from network import *


def input_abs(X, fold):
    o = np.zeros((len(X), X.shape[1], NW))
    for k in np.unique(fold):
        te = fold == k
        o[te] = windows(np.abs(X[te] - X[~te].mean(0)))
    return o
