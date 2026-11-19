"""Python port of the cost-sensitive one-vs-all RBF-SVM categorizer (fault_diagnosis.m, step 3).

MATLAB: fitcecoc(X, y, 'Learners', templateSVM('KernelFunction','rbf','Standardize',true,
'KernelScale','auto'), 'Coding','onevsall', 'Cost', C) with C(i,j) = min(N/(K*n_i), 10).
Here: per-class binary RBF-SVMs on standardized features, sample weights equal to the
misclassification cost of the sample's true class, prediction = argmax decision value.
The MATLAB 'auto' kernel scale is a subsampling heuristic; we use gamma = 1/p on
standardized features (sklearn 'scale'), so values can differ slightly from MATLAB.
"""
import numpy as np
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler


class CostSensitiveOVR:
    def __init__(self, n_classes=6, cap=10.0, cost_sensitive=True, C=1.0):
        self.K, self.cap, self.cs, self.C = n_classes, cap, cost_sensitive, C

    def fit(self, X, y):
        X = np.nan_to_num(np.asarray(X, float), nan=0.0, posinf=0.0, neginf=0.0)
        self.sc = StandardScaler().fit(X)
        Z = self.sc.transform(X)
        self.classes_ = np.unique(y)
        N = len(y)
        w = np.ones(N)
        if self.cs:
            for c in self.classes_:
                w[y == c] = min(N / (self.K * np.sum(y == c)), self.cap)
        self.models = {}
        for c in self.classes_:
            t = (y == c).astype(int)
            if t.min() == t.max():
                self.models[c] = None
                continue
            m = SVC(kernel="rbf", gamma="scale", C=self.C)
            m.fit(Z, t, sample_weight=w)
            self.models[c] = m
        return self

    def predict(self, X):
        X = np.nan_to_num(np.asarray(X, float), nan=0.0, posinf=0.0, neginf=0.0)
        Z = self.sc.transform(X)
        if len(self.classes_) == 1:
            return np.full(len(Z), self.classes_[0])
        D = np.column_stack([self.models[c].decision_function(Z) if self.models[c] is not None
                             else np.full(len(Z), 1e3) for c in self.classes_])
        return self.classes_[np.argmax(D, 1)]
