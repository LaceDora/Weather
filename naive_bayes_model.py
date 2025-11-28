import numpy as np
import math

class NaiveBayesManual:
    def __init__(self):
        self.means = {}
        self.vars = {}
        self.priors = {}

    # Huấn luyện mô hình
    def fit(self, X, y):
        X = np.array(X)
        y = np.array(y)
        labels = np.unique(y)

        for label in labels:
            X_c = X[y == label]
            
            # Sample mean & variance
            self.means[label] = np.mean(X_c, axis=0)
            self.vars[label]  = np.var(X_c, axis=0, ddof=1) + 1e-6  # tránh chia 0
            self.priors[label] = len(X_c) / len(X)

    # Gaussian PDF
    def gaussian(self, x, mean, var):
        return (1.0 / np.sqrt(2 * np.pi * var)) * np.exp(-(x - mean)**2 / (2 * var))

    # Dự đoán 1 hàng dữ liệu
    def predict_one(self, x):
        posteriors = {}

        for label in self.priors:
            mean = self.means[label]
            var  = self.vars[label]

            prior = np.log(self.priors[label])

            # sum log Gaussian PDF
            likelihood = np.sum(
                np.log(self.gaussian(x, mean, var) + 1e-12)
            )

            posteriors[label] = prior + likelihood

        return max(posteriors, key=posteriors.get)

    # Dự đoán nhiều hàng
    def predict(self, X):
        X = np.array(X)
        predictions = [self.predict_one(x) for x in X]
        return np.array(predictions)
