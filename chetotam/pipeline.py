import pandas as pd
import sklearn.base
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler


class TitanicFeaturePreprocessor(
    sklearn.base.TransformerMixin, sklearn.base.BaseEstimator
):
    def __init__(self, rare_threshold=9):
        self.rare_threshold = rare_threshold
        self.embarked_mode = None
        self.title_medians = None
        self.common_titles = None
        self.fare_median = None

    def fit(self, X, y=None):
        X = X.copy()

        # Embarked
        self.embarked_mode = X["Embarked"].mode()[0]

        # Title extraction
        X["Title"] = X["Name"].str.extract(r" ([A-Za-z]+)\.", expand=False)

        # keep only frequent titles
        title_counts = X["Title"].value_counts()
        self.common_titles = title_counts[
            title_counts >= self.rare_threshold
        ].index

        X["Title"] = X["Title"].where(
            X["Title"].isin(self.common_titles),
            "Other",
        )

        # Age median per title
        self.title_medians = X.groupby("Title")["Age"].median()

        # Fare median
        self.fare_median = X["Fare"].median()

        return self

    def transform(self, X):
        X = X.copy()

        # Embarked
        X["Embarked"] = X["Embarked"].fillna(self.embarked_mode)

        # Title
        X["Title"] = X["Name"].str.extract(r" ([A-Za-z]+)\.", expand=False)
        X["Title"] = X["Title"].where(
            X["Title"].isin(self.common_titles),
            "Other",
        )

        # Age
        X["Age"] = X["Age"].fillna(X["Title"].map(self.title_medians))
        X["Age"] = X["Age"].fillna(X["Age"].median())

        # Fare
        X["Fare"] = X["Fare"].fillna(self.fare_median)

        # Family size
        X["FamilySize"] = X["SibSp"] + X["Parch"] + 1

        # Drop unused
        X = X.drop(
            columns=["Cabin", "PassengerId", "Name", "Ticket", "SibSp", "Parch"]
        )

        return X


categorical = ["Sex", "Embarked", "Title"]

encoder = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), categorical),
    ],
    remainder=StandardScaler(),
)

pipe = Pipeline(
    [
        ("features", TitanicFeaturePreprocessor()),
        ("encoder", encoder),
        ("model", LogisticRegression(max_iter=1000)),
    ]
)


def main():
    data_train = pd.read_csv("train.csv")
    X_test = pd.read_csv("test.csv")

    X_train = data_train.drop(columns=["Survived"])
    y_train = data_train["Survived"]

    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)

    print(y_pred[:10])

    submission = pd.DataFrame({
    "PassengerId": X_test["PassengerId"],
    "Survived": y_pred})
    submission.to_csv("submission.csv", index=False)
  
    
main()
