import numpy as np

class LogisticRegressionManual:
    def __init__(self, lr=0.01, epochs=2000):
        self.lr = lr
        self.epochs = epochs

    def softmax(self, z):
        exp_z = np.exp(z - np.max(z, axis=1, keepdims=True))
        return exp_z / np.sum(exp_z, axis=1, keepdims=True)

    def fit(self, X, y):
        m, n = X.shape
        
        # Convert y to one-hot if needed
        if y.ndim == 1:
            k = len(np.unique(y))
            y_onehot = np.zeros((m, k))
            y_onehot[np.arange(m), y] = 1
            y = y_onehot
        else:
            k = y.shape[1]

        self.W = np.zeros((n, k))
        self.b = np.zeros((1, k))

        for epoch in range(self.epochs):
            z = np.dot(X, self.W) + self.b
            y_pred = self.softmax(z)

            dw = (1/m) * np.dot(X.T, (y_pred - y))
            db = (1/m) * np.sum((y_pred - y), axis=0, keepdims=True)

            self.W -= self.lr * dw
            self.b -= self.lr * db

            if epoch % 200 == 0:
                loss = -np.mean(np.sum(y * np.log(y_pred + 1e-12), axis=1))
                print(f"[Logistic] Epoch {epoch}, Loss: {loss:.4f}")

    def predict(self, X):
        z = np.dot(X, self.W) + self.b
        y_pred = self.softmax(z)
        return np.argmax(y_pred, axis=1), y_pred
