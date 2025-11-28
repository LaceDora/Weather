import numpy as np

class LinearRegressionManual:
    def __init__(self, lr=0.01, epochs=2000):
        self.lr = lr
        self.epochs = epochs

    def fit(self, X, y):
        y = y.reshape(-1, 1)             # đảm bảo là vector cột
        m, n = X.shape

        self.W = np.zeros((n, 1))
        self.b = 0

        for epoch in range(self.epochs):
            y_pred = np.dot(X, self.W) + self.b
            loss = np.mean((y_pred - y) ** 2)

            dW = (2/m) * np.dot(X.T, (y_pred - y))
            db = (2/m) * np.sum(y_pred - y)

            self.W -= self.lr * dW
            self.b -= self.lr * db

            if epoch % 200 == 0:
                print(f"[Linear] Epoch {epoch}, Loss: {loss:.4f}")

    def predict(self, X):
        return np.dot(X, self.W) + self.b
