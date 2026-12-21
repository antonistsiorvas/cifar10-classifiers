# Run after every step: python test_steps.py
# Each check runs only if the previous ones pass.
import numpy as np
from sklearn.datasets import load_digits
from sklearn.svm import SVC

from svm import SVM, linear, poly, rbf, smo

X3 = np.array([[2, 2], [0, 0], [3, 3]], dtype=float)
y3 = np.array([1, -1, 1])

digits = load_digits()
X, y = digits.data / 16.0, digits.target
X_train, y_train, X_test, y_test = X[:1200], y[:1200], X[1200:], y[1200:]
gamma = 1 / (X.shape[1] * X_train.var())


def step1_smo():
    alpha, b = smo(X3 @ X3.T, y3, C=10)
    assert np.allclose(alpha, [0.25, 0.25, 0]), f"alpha = {alpha}, expected [0.25 0.25 0]"
    assert np.isclose(b, -1), f"b = {b}, expected -1"
    alpha, _ = smo(X3 @ X3.T, y3, C=0.1)
    assert alpha.min() >= 0 and alpha.max() <= 0.1 + 1e-9, "alpha is outside [0, C], check the clipping"
    assert np.isclose(alpha @ y3, 0), "sum of alpha * y is not 0"


def step2_kernels():
    A, B = X[:5], X[5:12]
    assert np.allclose(linear(A, B), [[a @ b for b in B] for a in A]), "linear"
    assert np.allclose(poly(A, B, 0.5, 1.0, 2), [[(0.5 * (a @ b) + 1) ** 2 for b in B] for a in A]), "poly"
    assert np.allclose(rbf(A, B, 0.5), [[np.exp(-0.5 * ((a - b) ** 2).sum()) for b in B] for a in A]), "rbf"


def step3_decision():
    model = SVM(kernel="linear", C=10)
    pair = model.fit_pair(X3, y3, 1, -1)
    assert len(pair[2]) == 2, f"{len(pair[2])} support vectors, expected 2"
    f = model.decision(X3, pair)
    assert np.allclose(f, [1, -1, 2]), f"f = {f}, expected [1 -1 2]"


def step4_two_classes_vs_svc():
    mask = y_train < 2
    model = SVM(kernel="rbf", C=1.0, gamma=gamma)
    f = model.decision(X_test, model.fit_pair(X_train[mask], y_train[mask], 1, 0))
    svc = SVC(C=1.0, gamma=gamma).fit(X_train[mask], y_train[mask])
    diff = np.abs(f - svc.decision_function(X_test)).max()
    assert diff < 0.02, f"max difference from SVC = {diff:.4f}"


def step5_one_vs_one():
    model = SVM(kernel="rbf", C=1.0, gamma=gamma).fit(X_train, y_train)
    assert len(model.models) == 45, f"{len(model.models)} models, expected 45"
    svc = SVC(C=1.0, gamma=gamma).fit(X_train, y_train)
    same = np.mean(model.predict(X_test) == svc.predict(X_test))
    print(f"  ours: {model.score(X_test, y_test):.2%}  SVC: {svc.score(X_test, y_test):.2%}  same: {same:.2%}")
    assert same > 0.98, "too many different predictions from SVC"


for step in [step1_smo, step2_kernels, step3_decision, step4_two_classes_vs_svc, step5_one_vs_one]:
    try:
        step()
    except NotImplementedError:
        print(f"[TODO] {step.__name__}: not written yet")
        break
    except AssertionError as e:
        print(f"[FAIL] {step.__name__}: {e}")
        break
    print(f"[ OK ] {step.__name__}")
