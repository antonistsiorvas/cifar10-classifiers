import numpy as np


# ---------- Step 2: kernels, rows of A against rows of B ----------

def linear(A, B):
    return A @ B.T


def poly(A, B, gamma=1.0, r=1.0, d=3):
    return (gamma * (A @ B.T) + r) ** d


def rbf(A, B, gamma=1.0):
    dist2 = (A ** 2).sum(axis=1)[:, None] + (B ** 2).sum(axis=1)[None, :] - 2 * (A @ B.T)
    return np.exp(-gamma * np.maximum(dist2, 0))

KERNELS = {"linear": linear, "poly": poly, "rbf": rbf}


# ---------- Step 1: SMO for two classes, labels y in {-1, +1} ----------

def smo(K, y, C, tol=1e-3, max_iter=200000):
    alpha = np.zeros(len(y))
    F = -y.astype(float)

    for _ in range(max_iter):
        # 1. choose i (smallest F) and j (largest F) among the allowed samples
        i = np.argmin(np.where((((y>0) & (alpha<C)) | ((y<0) & (alpha>0))), F, np.inf))
        j = np.argmax(np.where((((y>0) & (alpha>0)) | ((y<0) & (alpha<C))), F, -np.inf))
        # 2. stop if F[j] - F[i] < tol
        if ((F[j]-F[i]) < tol):
            break
        # 3. eta and t
        eta = max(K[i, i]+K[j, j]-2*K[i, j],1e-12)
        t = (F[j]-F[i]) / eta
        # 4. clip t
        if y[i] > 0:
            limit_i = C-alpha[i]
        else:
            limit_i = alpha[i]
        if y[j] > 0:
            limit_j = alpha[j]
        else:  
            limit_j = C-alpha[j]
        t = min(t, limit_i, limit_j)
        # 5. update alpha[i], alpha[j], F
        alpha[i] += y[i]*t
        alpha[j] -= y[j]*t
        F += t*(K[i]-K[j])

    b = -(F[i] + F[j]) / 2
    return alpha, b


# ---------- Steps 3 and 5: one-vs-one SVM for many classes ----------

class SVM:

    def __init__(self, kernel="rbf", C=1.0, tol=1e-3, max_iter=200000, **kernel_params):
        self.kernel = KERNELS[kernel]
        self.kernel_params = kernel_params
        self.C = C
        self.tol = tol
        self.max_iter = max_iter

    def fit_pair(self, X, y, p, q):
        # Keep only the images of the classes p and q
        X_pair = []
        y_pair = []
        for i in range(len(y)):
            if y[i] == p:
                X_pair.append(X[i])
                y_pair.append(1)
            elif y[i] == q:
                X_pair.append(X[i])
                y_pair.append(-1)
        X_pair = np.array(X_pair)
        y_pair = np.array(y_pair)

        K = self.kernel(X_pair, X_pair, **self.kernel_params)
        alpha, b = smo(K, y_pair, self.C, self.tol, self.max_iter)

        # Keep only the support vectors (alpha > 0)
        sv = []
        coef = []
        for i in range(len(alpha)):
            if alpha[i] > 1e-8:
                sv.append(X_pair[i])
                coef.append(alpha[i] * y_pair[i])
        return p, q, np.array(sv), np.array(coef), b

    def fit(self, X, y):
        self.classes = np.unique(y)
        self.models = []
        for p in self.classes:
            for q in self.classes:
                if p < q:
                    self.models.append(self.fit_pair(X, y, p, q))
        return self

    def decision(self, X, model):
        p, q, sv, coef, b = model
        K = self.kernel(X, sv, **self.kernel_params)
        return K @ coef + b

    def predict(self, X):
        n_classes = len(self.classes)
        votes = np.zeros((len(X), n_classes))
        scores = np.zeros((len(X), n_classes))

        for model in self.models:
            p, q = model[0], model[1]
            f = self.decision(X, model)
            for i in range(len(X)):
                if f[i] > 0:
                    votes[i, p] += 1
                else:
                    votes[i, q] += 1
                scores[i, p] += f[i]
                scores[i, q] -= f[i]

        predictions = []
        for i in range(len(X)):
            best = 0
            for c in range(1, n_classes):
                if votes[i, c] > votes[i, best]:
                    best = c
                elif votes[i, c] == votes[i, best] and scores[i, c] > scores[i, best]:
                    best = c
            predictions.append(best)
        return np.array(predictions)

    def score(self, X, y):
        return np.mean(self.predict(X) == y)
