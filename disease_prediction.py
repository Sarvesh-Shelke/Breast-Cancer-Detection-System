import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.metrics import accuracy_score, recall_score, classification_report, ConfusionMatrixDisplay

# 1. Load data (built into scikit-learn, no download needed)
data = load_breast_cancer()
X, y = data.data, 1 - data.target   # 1 = malignant (disease), 0 = benign

# 2. Split: 80% training, 20% testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

# 3. Define models
nb = GaussianNB()
svm = make_pipeline(StandardScaler(), SVC(probability=True, random_state=42))
tree = DecisionTreeClassifier(max_depth=4, random_state=42)
forest = RandomForestClassifier(n_estimators=200, random_state=42)
voting = VotingClassifier([("nb", nb), ("svm", svm), ("rf", forest)], voting="soft")
models = {"Naive Bayes": nb, "SVM": svm, "Decision Tree": tree,
          "Random Forest": forest, "Voting Ensemble": voting}

# 4. Compare with cross-validation (on training data only), then test
cv_scores = {}
print(f"{'Model':18}{'CV Acc':>8}{'Test Acc':>10}{'Recall':>8}")
for name, model in models.items():
    cv_scores[name] = cross_val_score(model, X_train, y_train, cv=5).mean()
    pred = model.fit(X_train, y_train).predict(X_test)
    print(f"{name:18}{cv_scores[name]:8.3f}{accuracy_score(y_test, pred):10.3f}{recall_score(y_test, pred):8.3f}")

# 5. Pick the best model using CV score
best_name = max(cv_scores, key=cv_scores.get)
best = models[best_name]
pred = best.predict(X_test)
print("\nBest model:", best_name)
print(classification_report(y_test, pred, target_names=["Benign", "Malignant"]))

# 6. Graphs
ConfusionMatrixDisplay.from_predictions(y_test, pred, display_labels=["Benign", "Malignant"])
plt.title(best_name)
plt.savefig("confusion_matrix.png", bbox_inches="tight")
plt.figure(figsize=(8, 4))
plt.bar(list(cv_scores), list(cv_scores.values()))
plt.ylim(0.85, 1.0)
plt.ylabel("Cross-validation accuracy (axis starts at 0.85)")
plt.savefig("model_comparison.png", bbox_inches="tight")

# 7. Predict for one test patient
sample = X_test[0].reshape(1, -1)
prob = best.predict_proba(sample)[0][1]
print(f"Sample patient: {'Malignant' if prob >= 0.5 else 'Benign'} "
      f"(malignant probability {prob:.1%}), actual: {'Malignant' if y_test[0] else 'Benign'}")
plt.show()
