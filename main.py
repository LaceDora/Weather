# -*- coding: utf-8 -*-
# Giao diện chính Dự báo Thời tiết
import sys
sys.stdout.reconfigure(encoding='utf-8')
import numpy as np
import pandas as pd
from PyQt5.QtWidgets import (
    QApplication, QWidget, QLabel, QLineEdit, QPushButton,
    QVBoxLayout, QMessageBox, QComboBox
)
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QFont

from logistic_model import LogisticRegressionManual
from linear_model import LinearRegressionManual
from naive_bayes_model import NaiveBayesManual


#ĐỌC và LẤY DỮ LIỆU
df = pd.read_csv("weather.csv")
X_raw = df[['Temperature', 'Humidity', 'Pressure', 'WindSpeed']].values
y = df['WeatherType'].values
k = len(np.unique(y))
y_onehot = np.eye(k)[y]

# Chuẩn hóa (dùng toàn bộ dữ liệu để chuẩn hóa)
X_mean, X_std = X_raw.mean(axis=0), X_raw.std(axis=0)
X = (X_raw - X_mean) / X_std

# TRAIN/TEST SPLIT
np.random.seed(42)
m = X.shape[0]
perm = np.random.permutation(m)
train_end = int(0.8 * m)
train_idx, test_idx = perm[:train_end], perm[train_end:]

X_train, X_test = X[train_idx], X[test_idx]
y_train, y_test = y[train_idx], y[test_idx]
y_train_onehot = y_onehot[train_idx]
y_test_onehot = y_onehot[test_idx]

#HUẤN LUYỆN
print("🔹 Đang huấn luyện Logistic Regression (train set)...")
log_model = LogisticRegressionManual(lr=0.05, epochs=2000)
log_model.fit(X_train, y_train_onehot)

print("🔹 Đang huấn luyện Linear Regression (train set)...")
lin_model = LinearRegressionManual(lr=0.01, epochs=2000)
lin_model.fit(X_train, y_train.reshape(-1, 1))


print("🔹 Đang huấn luyện Naive Bayes (train set)...")
nb_model = NaiveBayesManual()
nb_model.fit(X_train, y_train)
print("✅ Huấn luyện xong!\n")

#ĐÁNH GIÁ
print("🔸 So sánh Logistic / Linear Regression / Naive Bayes trên tập test:")
y_pred_log, _ = log_model.predict(X_test)
y_pred_lin_raw = lin_model.predict(X_test).flatten()
y_pred_lin = np.clip(np.round(y_pred_lin_raw).astype(int), 0, k - 1)
y_pred_nb = nb_model.predict(X_test)

log_acc = np.mean(y_pred_log == y_test)
lin_acc = np.mean(y_pred_lin == y_test)
nb_acc = np.mean(y_pred_nb == y_test)

print(f"+ Logistic Regression accuracy (test): {log_acc*100:.2f}%")
print(f"+ Linear Regression accuracy (test, rounded): {lin_acc*100:.2f}%")
print(f"+ Naive Bayes accuracy (test): {nb_acc * 100:.2f}%")

#GIAO DIỆN
class WeatherApp(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("🌤️ Dự báo Thời tiết Việt Nam")
        self.setGeometry(700, 200, 500, 420)
        self.initUI()
        self.apply_styles()

    def initUI(self):
        title = QLabel("Máy Học - Dự Báo Thời Tiết - Nhóm 14 ")
        title.setAlignment(Qt.AlignCenter)
        title.setFont(QFont("Arial", 22, QFont.Bold))
        title.setStyleSheet("color: #0b5394; margin-bottom: 16px;")

        self.algo_label = QLabel("Chọn thuật toán:")
        self.algo_box = QComboBox()
        self.algo_box.addItems(["Logistic Regression", "Linear Regression", "Naive Bayes"])

        self.temp_label = QLabel("Nhiệt độ (°C):")
        self.temp_input = QLineEdit()

        self.hum_label = QLabel("Độ ẩm (%):")
        self.hum_input = QLineEdit()

        self.pres_label = QLabel("Áp suất (hPa):")
        self.pres_input = QLineEdit()

        self.wind_label = QLabel("Tốc độ gió (km/h):")
        self.wind_input = QLineEdit()

        self.predict_btn = QPushButton("📡 Dự báo ngay")
        self.predict_btn.clicked.connect(self.predict_weather)
        self.predict_btn.setCursor(Qt.PointingHandCursor)

        layout = QVBoxLayout()
        layout.setSpacing(12)
        layout.setContentsMargins(24, 24, 24, 24)
        for w in [
            title,
            self.algo_label, self.algo_box,
            self.temp_label, self.temp_input,
            self.hum_label, self.hum_input,
            self.pres_label, self.pres_input,
            self.wind_label, self.wind_input,
            self.predict_btn
        ]:
            layout.addWidget(w)

        self.setLayout(layout)

    def apply_styles(self):
        # lấy file style.qss
        try:
            with open("style.qss", "r", encoding="utf-8") as f:
                self.setStyleSheet(f.read())
        except Exception:
            self.setStyleSheet("""""")

    def predict_weather(self):
        try:
            temp = float(self.temp_input.text())
            hum = float(self.hum_input.text())
            pres = float(self.pres_input.text())
            wind = float(self.wind_input.text())
        except ValueError:
            QMessageBox.warning(self, "Lỗi", "Vui lòng nhập số hợp lệ!")
            return
        
         # Kiểm tra hợp lệ
        if not (0 <= hum <= 100):
            QMessageBox.warning(self, "Lỗi", "Độ ẩm phải từ 0–100%.")
            return
        if not (800 <= pres <= 1100):
            QMessageBox.warning(self, "Lỗi", "Áp suất 800–1100 hPa.")
            return
        if not (0 <= wind <= 150):
            QMessageBox.warning(self, "Lỗi", "Gió 0–150 km/h.")
            return
        if not (-10 <= temp <= 50):
            QMessageBox.warning(self, "Lỗi", "Nhiệt độ -10°C đến 50°C.")
            return

        data = np.array([[temp, hum, pres, wind]])
        data = (data - X_mean) / X_std
        algo = self.algo_box.currentText()

        # kiểu thời tiết
        weather_map = {
            0: "☀️ Trời nắng",
            1: "🌦️ Mưa rào nhẹ",
            2: "🌧️ Mưa to",
            3: "⛅ Nhiều mây",
            4: "🌩️ Dông, sấm chớp"
        }

        if algo == "Logistic Regression":
            pred, probs = log_model.predict(data)
            result_text = f"{weather_map.get(pred[0], 'Không xác định')}\n\n"
            result_text += "Xác suất:\n"
            for i, label in weather_map.items():
                if i < probs.shape[1]:
                    result_text += f"{label}: {probs[0][i]*100:.1f}%\n"
        elif algo == "Linear Regression":
            pred = lin_model.predict(data)
            pred = int(np.clip(np.round(pred[0][0]), 0, k - 1))
            result_text = f"{weather_map.get(pred, 'Không xác định')}"
        elif algo == "Naive Bayes":
            pred = nb_model.predict(data)[0]
            result_text = weather_map.get(pred, "Không xác định")

        QMessageBox.information(self, "Kết quả dự báo", result_text)


if __name__ == '__main__':
    app = QApplication(sys.argv)
    window = WeatherApp()
    window.show()
    sys.exit(app.exec_())
