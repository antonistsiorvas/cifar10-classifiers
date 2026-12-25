import numpy as np

# kernel functions

def linear(A, B):
    return A @ B.T


def poly(A, B, gamma=1.0, r=1.0, d=3):
    return ((A @ B.T)*gamma + r)**d

def rbf(A, B, gamma=1.0):
    norm_A = np.sum(A**2, axis=1)[:, None]
    norm_B = np.sum(B**2, axis=1)[None, :]
    sq_dist = norm_A + norm_B - 2*(A @ B.T)
    return np.exp(-gamma * np.maximum(sq_dist, 0))

KERNELS = {"linear": linear, "poly": poly, "rbf": rbf}


# SMO algorithm implementation

def smo(K, y, C, tol=1e-3, max_iter=200000):
    alpha = np.zeros(len(y))
    F = -y.astype(float)

    for _ in range(max_iter):
        # best_i = np.inf
        # best_j = -np.inf
        # for k in range(len(F)):
        #     if ((y[k] > 0 and alpha[k] < C) or (y[k] < 0 and alpha[k] > 0)):
        #         if F[k] < best_i:
        #             best_i = F[k]
        #             i = k
        #     if ((y[k] > 0 and alpha[k] > 0) or (y[k] < 0 and alpha[k] < C)):
        #         if F[k] > best_j:
        #             best_j = F[k]
        #             j = k
        # Claude Code suggested implementing finding i and j using NumPy because it runs faster this way
        can_go_up = ((y > 0) & (alpha < C)) | ((y < 0) & (alpha > 0))
        can_go_down = ((y > 0) & (alpha > 0)) | ((y < 0) & (alpha < C))
        i = np.argmin(np.where(can_go_up, F, np.inf))
        j = np.argmax(np.where(can_go_down, F, -np.inf))

        if (F[j] - F[i]) < tol:
            break

        eta = max(K[i, i] + K[j,j] - 2*K[i,j],1e-12) # never divide by zero
        t = (F[j]-F[i])/eta

        if y[i] > 0:
            limit_i = C-alpha[i]
        else:
            limit_i = alpha[i]
        if y[j] > 0:
            limit_j = alpha[j]
        else:
            limit_j = C-alpha[j]
        t = min(t,limit_i,limit_j)

        alpha[i] += y[i]*t
        alpha[j] -= y[j]*t 
        
        # for k in range(len(F)):
        #     F[k] += t*(K[i,k]-K[j,k])
        # Claude Code suggested I do this step in one line so that it runs faster
        F += t*(K[i]-K[j])
        

    b = -(F[i]+F[j])/2
    return alpha, b




class SVM:

    def __init__(self, kernel="rbf", C=1.0, tol=1e-3, max_iter=200000, **kernel_params):
        self.kernel = KERNELS[kernel]
        self.kernel_params = kernel_params
        self.C = C
        self.tol = tol
        self.max_iter = max_iter

    def fit_pair(self, X, y, p, q):
        # keeping only the images of the classes I want (p and q)
        # then change their labels to 1 and -1
        # and turn them into NumPy arrays
        X_pair = []
        y_pair = []
        for i in range(len(y)):
            if y[i] == p:
                X_pair.append(X[i])
                y_pair.append(1)
            if y[i] == q:
                X_pair.append(X[i])
                y_pair.append(-1)
        X_pair = np.array(X_pair)
        y_pair = np.array(y_pair)

        # compute the kernel matrix and then run the SMO algo 
        K = self.kernel(X_pair, X_pair, **self.kernel_params)
        alpha, b = smo(K, y_pair, self.C, self.tol, self.max_iter)

        # keep only the support vectors (aka alpha>0), using np so that it's faster (my idea this time so that i dont use a loop and Claude told me why to use [0] at the end of np.where)
        is_support_vector = np.where(alpha > 1e-8)[0]
        support_vectors = X_pair[is_support_vector]
        support_vector_coefs = alpha[is_support_vector] * y_pair[is_support_vector]
        return p, q, support_vectors, support_vector_coefs, b


    def fit(self, X, y):
        # create all models for all pairs of classes (one-vs-one)
        self.classes = np.unique(y)
        self.models = []
        for i in range(len(self.classes)):
            for j in range(i+1, len(self.classes)):
                cur_model = self.fit_pair(X,y,self.classes[i],self.classes[j])
                self.models.append(cur_model)
        return self

    def decision(self, X, model):
        # calculates f(x) for every x in X using the model from the output of the fit_pair()
        p, q, sv, coef, b = model
        K = self.kernel(X, sv, **self.kernel_params)
        return K @ coef + b

    def predict(self, X):
        # Votes of all the pairs, ties are broken by the sum of f(x)
        n_classes = len(self.classes)
        votes = np.zeros((len(X), n_classes))
        scores = np.zeros((len(X), n_classes))
        for model in self.models:
            p = model[0]
            q = model[1]
            f = self.decision(X, model)
            for i in range(X.shape[0]):
                if f[i]>=0:
                    votes[i, p] += 1
                else:
                    votes[i, q] += 1
                scores[i, p] += f[i]
                scores[i, q] -= f[i]

        preds = []
        for i in range(X.shape[0]):
            cur_pred = 0
            for j in range(1, n_classes):
                if votes[i, cur_pred] < votes[i, j]:
                    cur_pred = j
                elif (votes[i, cur_pred] == votes[i, j]) and (scores[i,cur_pred]<scores[i,j]):
                    cur_pred = j
            preds.append(cur_pred)
        return np.array(preds)


    def score(self, X, y):
        return np.mean(self.predict(X) == y)
