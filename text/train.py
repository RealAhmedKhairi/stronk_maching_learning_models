import os
import joblib
from preprocessing import load_bbc, clean_text
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

df = load_bbc(os.path.join(os.path.dirname(__file__), "dataset", "bbc"))
df = df.drop_duplicates(subset="text", ignore_index=True)
df["clean_text"] = df["text"].apply(clean_text)

X, y = df["clean_text"], df["label"]
X_train, X_valtest, y_train, y_valtest = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
X_val, X_test, y_val, y_test = train_test_split(X_valtest, y_valtest, test_size=0.5, random_state=42, stratify=y_valtest)

tfidf = TfidfVectorizer()

X_train_vectorized = tfidf.fit_transform(X_train)
X_val_transformed = tfidf.transform(X_val)
X_test_transformed = tfidf.transform(X_test)

C_values = [0.001, 0.01, 0.1, 1, 10, 100]
scores = {}

for c in C_values:
    lgr = LogisticRegression(C=c, random_state=42, max_iter=100)
    lgr.fit(X_train_vectorized, y_train)
    score = lgr.score(X_val_transformed, y_val)
    scores[c] = score

best_C = max(scores, key=scores.get)

best_lgr = LogisticRegression(C=best_C, random_state=42, max_iter=100)
best_lgr.fit(X_train_vectorized, y_train)
y_pred = best_lgr.predict(X_test_transformed)
print(accuracy_score(y_test, y_pred))
print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred))

svm_scores = {}
for c in C_values:
    svm = LinearSVC(C=c, random_state=42, dual="auto")
    svm.fit(X_train_vectorized, y_train)
    val_score = svm.score(X_val_transformed, y_val)
    svm_scores[c] = val_score

best_svm_C = max(svm_scores, key=svm_scores.get)

best_svm = LinearSVC(C=best_svm_C, random_state=42, dual="auto")
best_svm.fit(X_train_vectorized, y_train)

svm_y_pred = best_svm.predict(X_test_transformed)
print("LinearSVC Test Accuracy:", accuracy_score(y_test, svm_y_pred))
print(confusion_matrix(y_test, svm_y_pred))
print(classification_report(y_test, svm_y_pred))

models_dir = os.path.join(os.path.dirname(__file__), "..", "models")
os.makedirs(models_dir, exist_ok=True)
joblib.dump(tfidf, os.path.join(models_dir, "text_tfidf.joblib"))
joblib.dump(best_lgr, os.path.join(models_dir, "text_lr_model.joblib"))
joblib.dump(best_svm, os.path.join(models_dir, "text_svm_model.joblib"))
