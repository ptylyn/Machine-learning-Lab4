import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, classification_report, ConfusionMatrixDisplay
from sklearn.datasets import load_breast_cancer
from docx import Document
from docx.shared import Pt
from docx.enum.text import WD_PARAGRAPH_ALIGNMENT
from docx.shared import Inches

# Load dataset
data = load_breast_cancer()
X = data.data
y = data.target

# Chia tập dữ liệu thành tập huấn luyện và tập kiểm tra
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Chuẩn hóa dữ liệu
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Huấn luyện mô hình SVM
svm_model = SVC(kernel='linear', random_state=42)
svm_model.fit(X_train, y_train)
svm_pred = svm_model.predict(X_test)
svm_f1 = f1_score(y_test, svm_pred)
svm_report = classification_report(y_test, svm_pred)

# Huấn luyện mô hình Logistic Regression
logreg_model = LogisticRegression(random_state=42)
logreg_model.fit(X_train, y_train)
logreg_pred = logreg_model.predict(X_test)
logreg_f1 = f1_score(y_test, logreg_pred)
logreg_report = classification_report(y_test, logreg_pred)

# So sánh kết quả
comparison = f"SVM F1-score: {svm_f1:.4f}\nLogistic Regression F1-score: {logreg_f1:.4f}\n"

# Lưu kết quả vào file Word
doc = Document()
doc.add_heading('So sánh SVM và Logistic Regression', level=1).alignment = WD_PARAGRAPH_ALIGNMENT.CENTER

# Thêm kết quả
doc.add_heading('Kết quả chạy mô hình', level=2)
p = doc.add_paragraph(f"SVM F1-score: {svm_f1:.4f}\n")
p.add_run(f"Logistic Regression F1-score: {logreg_f1:.4f}").bold = True

# Thêm báo cáo phân loại
doc.add_heading('Báo cáo phân loại', level=2)
doc.add_paragraph('SVM Classification Report:')
doc.add_paragraph(svm_report)
doc.add_paragraph('Logistic Regression Classification Report:')
doc.add_paragraph(logreg_report)

# Đánh giá
conclusion = "Nhìn chung, thuật toán có F1-score cao hơn sẽ có khả năng phân loại tốt hơn."
doc.add_heading('Đánh giá', level=2)
doc.add_paragraph(comparison + conclusion)

# Vẽ ma trận nhầm lẫn
fig, axes = plt.subplots(1, 2, figsize=(10, 5))
ConfusionMatrixDisplay.from_estimator(svm_model, X_test, y_test, ax=axes[0], cmap='Blues')
axes[0].set_title('Confusion Matrix - SVM')
ConfusionMatrixDisplay.from_estimator(logreg_model, X_test, y_test, ax=axes[1], cmap='Oranges')
axes[1].set_title('Confusion Matrix - Logistic Regression')
plt.tight_layout()
plt.savefig("confusion_matrices.png")
plt.close()

# Thêm hình ảnh vào file Word
doc.add_heading('Ma trận nhầm lẫn', level=2)
doc.add_picture("confusion_matrices.png", width=Inches(6))

# Lưu file Word
doc.save("SVM_vs_LogReg_Comparison.docx")

print("Kết quả đã được lưu vào file SVM_vs_LogReg_Comparison.docx.")
