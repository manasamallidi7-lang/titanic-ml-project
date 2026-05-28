import pandas as pd

# Load dataset
data = pd.read_csv("train.csv")

print("First 5 Rows")
print(data.head())

# Select features and target
X = data[['Pclass', 'Sex', 'Age', 'Fare']]
y = data['Survived']

# Convert male/female to numbers
X['Sex'] = X['Sex'].map({'male': 0, 'female': 1})

# Fill missing Age values
X['Age'] = X['Age'].fillna(X['Age'].mean())

# Split data into training and testing
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Import metrics
from sklearn.metrics import accuracy_score, f1_score

# ---------------- Logistic Regression ----------------

from sklearn.linear_model import LogisticRegression

lr = LogisticRegression()

lr.fit(X_train, y_train)

pred1 = lr.predict(X_test)

lr_accuracy = accuracy_score(y_test, pred1)
lr_f1 = f1_score(y_test, pred1)

print("\nLogistic Regression")
print("Accuracy:", lr_accuracy)
print("F1 Score:", lr_f1)

# ---------------- KNN ----------------

from sklearn.neighbors import KNeighborsClassifier

knn = KNeighborsClassifier()

knn.fit(X_train, y_train)

pred2 = knn.predict(X_test)

knn_accuracy = accuracy_score(y_test, pred2)
knn_f1 = f1_score(y_test, pred2)

print("\nKNN")
print("Accuracy:", knn_accuracy)
print("F1 Score:", knn_f1)

# ---------------- Decision Tree ----------------

from sklearn.tree import DecisionTreeClassifier

dt = DecisionTreeClassifier()

dt.fit(X_train, y_train)

pred3 = dt.predict(X_test)

dt_accuracy = accuracy_score(y_test, pred3)
dt_f1 = f1_score(y_test, pred3)

print("\nDecision Tree")
print("Accuracy:", dt_accuracy)
print("F1 Score:", dt_f1)

# ---------------- Comparison Table ----------------

print("\nComparison Table")

comparison = pd.DataFrame({
    'Algorithm': ['Logistic Regression', 'KNN', 'Decision Tree'],
    'Accuracy': [lr_accuracy, knn_accuracy, dt_accuracy],
    'F1 Score': [lr_f1, knn_f1, dt_f1]
})

print(comparison)