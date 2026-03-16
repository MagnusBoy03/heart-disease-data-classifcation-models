import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_score, recall_score, f1_score
from sklearn.base import clone

df = pd.read_csv("heart.csv")

#Data Preprocessing
print(df.head())

print("Dataset shape:")
print(df.shape)

print("\nColumn names:")
print(df.columns)

print("\nDataset information:")
print(df.info())

print("\nStatistical summary:")
print(df.describe())

print("Missing values in each column:")
print(df.isnull().sum())

print("\nNumber of duplicated rows:")
print(df.duplicated().sum())


if(df.duplicated().sum() > 0):
    df = df.drop_duplicates()
    print("\nDropped duplicated records")
    print("\nDataset information:")
    print(df.info())


#Data Visualisation

df.hist(figsize=(12,10))

plt.suptitle("Feature Distributions in Heart Disease Dataset")

plt.show()


plt.figure(figsize=(12,10))

corr = df.corr()

sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f")

plt.title("Feature Correlation Heatmap")

plt.show()

"""
features = df.columns.drop("target")

for i in range(len(features)):
    for j in range(i+1, len(features)):

        plt.figure()

        sns.scatterplot(
            x=df[features[i]],
            y=df[features[j]],
        )

        plt.title(f"{features[i]} vs {features[j]}")
        plt.xlabel(features[i])
        plt.ylabel(features[j])

        plt.show()
"""
#Separation

X = df.drop("target", axis=1)
y = df["target"]

#print("Features shape:", X.shape)
#print("Target shape:", y.shape)

# Split first"""
"""
X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.66,
    random_state=42,
    stratify=y_temp
)
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)
X_test = scaler.transform(X_test)
"""
"""
#Second approach, scale before splitting
scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

print("Scaled feature shape:", X_scaled.shape)

X_train, X_temp, y_train, y_temp = train_test_split(
    X_scaled,
    y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.66,
    random_state=42,
    stratify=y_temp
)

print("Training set:", X_train.shape)
print("Validation set:", X_val.shape)
print("Test set:", X_test.shape)

"""
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, solver="liblinear"),
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "Decision Tree": DecisionTreeClassifier(random_state=42)
}
results = []
"""
for name, model in models.items():

    print("\n==============================")
    print(f"Model: {name}")
    print("==============================")

    # Train
    model.fit(X_train, y_train)

    # Validation prediction
    y_val_pred = model.predict(X_val)

    print("\nValidation Accuracy:")
    val_acc = accuracy_score(y_val, y_val_pred)
    print(val_acc)

    print("\nValidation Classification Report:")
    print(classification_report(y_val, y_val_pred))

    # Test prediction
    y_test_pred = model.predict(X_test)

    print("\nTest Accuracy:")
    test_acc = accuracy_score(y_test, y_test_pred)
    print(test_acc)

    print("\nTest Confusion Matrix:")
    print(confusion_matrix(y_test, y_test_pred))

    # Save results for comparison later
    results.append((name, val_acc, test_acc))

"""
#Kfold
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

for name, model in models.items():

    acc_scores = []
    prec_scores = []
    rec_scores = []
    f1_scores = []

    print("\n==============================")
    print(f"Model: {name}")
    print("==============================")

    for fold, (train_index, test_index) in enumerate(skf.split(X, y), start=1):

        X_train_fold = X.iloc[train_index]
        X_test_fold = X.iloc[test_index]
        y_train_fold = y.iloc[train_index]
        y_test_fold = y.iloc[test_index]

        scaler = StandardScaler()
        X_train_fold = scaler.fit_transform(X_train_fold)
        X_test_fold = scaler.transform(X_test_fold)

        current_model = clone(model)
        current_model.fit(X_train_fold, y_train_fold)

        y_pred = current_model.predict(X_test_fold)

        acc = accuracy_score(y_test_fold, y_pred)
        prec = precision_score(y_test_fold, y_pred)
        rec = recall_score(y_test_fold, y_pred)
        f1 = f1_score(y_test_fold, y_pred)

        acc_scores.append(acc)
        prec_scores.append(prec)
        rec_scores.append(rec)
        f1_scores.append(f1)

        print(f"\nFold {fold}")
        print(f"Accuracy:  {acc:.4f}")
        print(f"Precision: {prec:.4f}")
        print(f"Recall:    {rec:.4f}")
        print(f"F1-score:  {f1:.4f}")

        print("Confusion Matrix:")
        print(confusion_matrix(y_test_fold, y_pred))

    print("\n----- Average Results -----")
    print(f"Average Accuracy:  {np.mean(acc_scores):.4f}")
    print(f"Average Precision: {np.mean(prec_scores):.4f}")
    print(f"Average Recall:    {np.mean(rec_scores):.4f}")
    print(f"Average F1-score:  {np.mean(f1_scores):.4f}")