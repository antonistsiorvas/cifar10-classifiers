import numpy as np


# ---------- Kernels: rows of A against rows of B ----------

def linear(A, B):
    return A @ B.T


def poly(A, B, gamma=1.0, r=1.0, d=3):
    return (gamma * (A @ B.T) + r) ** d


def rbf(A, B, gamma=1.0):
    # ||a - b||^2 = ||a||^2 + ||b||^2 - 2 a.b
    dist2 = (A ** 2).sum(axis=1)[:, None] + (B ** 2).sum(axis=1)[None, :] - 2 * (A @ B.T)
    return np.exp(-gamma * np.maximum(dist2, 0))


KERNELS = {"linear": linear, "poly": poly, "rbf": rbf}


# ---------- SMO: SVM for two classes, labels y in {-1, +1} ----------

def smo(K, y, C, tol=1e-3, max_iter=200000):
    alpha = np.zeros(len(y))
    F = -y.astype(float)  # F_i = sum_j alpha_j y_j K_ij - y_i

    for _ in range(max_iter):
        # 1. The pair that violates the KKT conditions the most
        can_be_i = ((y > 0) & (alpha < C)) | ((y < 0) & (alpha > 0))
        can_be_j = ((y > 0) & (alpha > 0)) | ((y < 0) & (alpha < C))
        i = np.argmin(np.where(can_be_i, F, np.inf))
        j = np.argmax(np.where(can_be_j, F, -np.inf))

        # 2. Stop when the violation is small enough
        if F[j] - F[i] < tol:
            break

        # 3. Best step for this pair
        eta = max(K[i, i] + K[j, j] - 2 * K[i, j], 1e-12)
        t = (F[j] - F[i]) / eta

        # 4. Clip it so that both alphas stay in [0, C]
        limit_i = C - alpha[i] if y[i] > 0 else alpha[i]
        limit_j = alpha[j] if y[j] > 0 else C - alpha[j]
        t = min(t, limit_i, limit_j)

        # 5. Update
        alpha[i] += y[i] * t
        alpha[j] -= y[j] * t
        F += t * (K[i] - K[j])
    else:
        print("Warning: SMO stopped at max_iter before converging")

    b = -(F[i] + F[j]) / 2
    return alpha, b


# ---------- One-vs-one SVM for many classes ----------

class SVM:

    def __init__(self, kernel="rbf", C=1.0, tol=1e-3, max_iter=200000, **kernel_params):
        self.kernel = KERNELS[kernel]
        self.kernel_params = kernel_params
        self.C = C
        self.tol = tol
        self.max_iter = max_iter

    def fit(self, X, y):
        self.classes = np.unique(y)
        self.models = []
        for p in range(len(self.classes)):
            for q in range(p + 1, len(self.classes)):
                mask = (y == self.classes[p]) | (y == self.classes[q])
                X_pair = X[mask]
                y_pair = np.where(y[mask] == self.classes[p], 1, -1)

                K = self.kernel(X_pair, X_pair, **self.kernel_params)
                alpha, b = smo(K, y_pair, self.C, self.tol, self.max_iter)

                # Only the support vectors are needed for predictions
                sv = alpha > 1e-8
                self.models.append((p, q, X_pair[sv], alpha[sv] * y_pair[sv], b))
        return self

    def predict(self, X):
        votes = np.zeros((len(X), len(self.classes)))
        scores = np.zeros((len(X), len(self.classes)))
        for p, q, sv, coef, b in self.models:
            f = self.kernel(X, sv, **self.kernel_params) @ coef + b
            votes[f > 0, p] += 1
            votes[f <= 0, q] += 1
            scores[:, p] += f
            scores[:, q] -= f

        # Most votes wins, ties are broken by the sum of f
        tied_for_first = votes == votes.max(axis=1, keepdims=True)
        return self.classes[np.where(tied_for_first, scores, -np.inf).argmax(axis=1)]

    def score(self, X, y):
        return np.mean(self.predict(X) == y)
