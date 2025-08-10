import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from docx import Document

file_path = 'sentiment140.csv'  
cols = ['target', 'id', 'date', 'flag', 'user', 'text']
df = pd.read_csv(file_path, encoding='latin1', names=cols)

subset_size = 3000  
df = df[['target', 'text']].sample(n=subset_size, random_state=42)

df['target'] = df['target'].map({0: 0, 4: 1})

vectorizer = TfidfVectorizer(max_features=10000)
X = vectorizer.fit_transform(df['text']).toarray()
y = df['target'].values

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = MLPClassifier(hidden_layer_sizes=(128, 64), activation='relu', solver='adam', max_iter=10, batch_size=512, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
report = classification_report(y_test, y_pred)

# Vẽ biểu đồ ma trận nhầm lẫn
cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Negative', 'Positive'])
disp.plot(cmap=plt.cm.Blues)
plt.title('Confusion Matrix')
plt.savefig('confusion_matrix.png')
plt.show()

# Lưu kết quả vào file Word
doc = Document()
doc.add_heading('Kết quả huấn luyện mô hình ANN (MLPClassifier)', level=1)
doc.add_paragraph('Sử dụng dữ liệu Sentiment140 để phân loại cảm xúc.')
doc.add_paragraph(f"Số mẫu dữ liệu: {subset_size}")
doc.add_paragraph("Cấu trúc mô hình: MLPClassifier với 2 lớp ẩn (128, 64) sử dụng ReLU và Adam")
doc.add_paragraph("\nBáo cáo phân loại:")
doc.add_paragraph(report)

doc.add_paragraph("\nBiểu đồ ma trận nhầm lẫn:")
doc.add_picture('confusion_matrix.png')

doc.save('MLPClassifier_Sentiment140_Result.docx')
print("Hoàn thành! Kết quả đã lưu vào file MLPClassifier_Sentiment140_Result.docx")