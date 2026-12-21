import numpy as np


# ---------- Step 2: kernels, rows of A against rows of B ----------

def linear(A, B):
    raise NotImplementedError


def poly(A, B, gamma=1.0, r=1.0, d=3):
    raise NotImplementedError


def rbf(A, B, gamma=1.0):
    raise NotImplementedError


KERNELS = {"linear": linear, "poly": poly, "rbf": rbf}


# ---------- Step 1: SMO for two classes, labels y in {-1, +1} ----------

def smo(K, y, C, tol=1e-3, max_iter=200000):
    alpha = np.zeros(len(y))
    F = -y.astype(float)

    for _ in range(max_iter):
        # 1. choose i (smallest F) and j (largest F) among the allowed samples
        # 2. stop if F[j] - F[i] < tol
        # 3. eta and t
        # 4. clip t
        # 5. update alpha[i], alpha[j], F
        raise NotImplementedError

    # b = -(F[i] + F[j]) / 2
    # return alpha, b


# ---------- Steps 3 and 5: one-vs-one SVM for many classes ----------

class SVM:

    def __init__(self, kernel="rbf", C=1.0, tol=1e-3, max_iter=200000, **kernel_params):
        self.kernel = KERNELS[kernel]
        self.kernel_params = kernel_params
        self.C = C
        self.tol = tol
        self.max_iter = max_iter

    def fit_pair(self, X, y, p, q):
        # Train one SVM: class p is +1, class q is -1, all other classes are ignored
        # Return (p, q, support vectors, alpha * y of the support vectors, b)
        raise NotImplementedError

    def fit(self, X, y):
        # self.models = list with the result of fit_pair for every pair p < q
        self.classes = np.unique(y)
        raise NotImplementedError

    def decision(self, X, model):
        # f(x) of one model from self.models, for every row of X
        raise NotImplementedError

    def predict(self, X):
        # Votes of all the pairs, ties are broken by the sum of f(x)
        raise NotImplementedError

    def score(self, X, y):
        return np.mean(self.predict(X) == y)
