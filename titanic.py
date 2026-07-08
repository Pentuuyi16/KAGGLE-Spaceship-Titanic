import pandas as pd
import numpy as np

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score

from sklearn.model_selection import GridSearchCV

train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")

train.head()
train.info()

for df in [train, test]:
    df[["Deck", "CabinNum", "Side"]] = df["Cabin"].str.split("/", expand=True)
    df["CabinNum"] = pd.to_numeric(df["CabinNum"])
    df["GroupId"] = df["PassengerId"].str.split("_").str[0]

group_sizes = pd.concat([train["GroupId"], test["GroupId"]]).value_counts()
train["GroupSize"] = train["GroupId"].map(group_sizes)
test["GroupSize"] = test["GroupId"].map(group_sizes)

spend_cols = ["RoomService", "FoodCourt", "ShoppingMall", "Spa", "VRDeck"]
train["TotalSpend"] = train[spend_cols].sum(axis=1)
test["TotalSpend"] = test[spend_cols].sum(axis=1)

train.head()

train[["PassengerId", "Cabin", "Deck", "CabinNum", "Side", "GroupId", "GroupSize", "TotalSpend"]].head()

X = train.drop(["Transported", "PassengerId", "Cabin", "Name", "GroupId"], axis=1)
y = train["Transported"]

X_test_final = test.drop(["PassengerId", "Cabin", "Name", "GroupId"], axis=1)

X.info()

num_features = ["Age", "RoomService", "FoodCourt", "ShoppingMall",
                 "Spa", "VRDeck", "CabinNum", "GroupSize", "TotalSpend"]
cat_features = ["HomePlanet", "CryoSleep", "Destination", "VIP", "Deck", "Side"]

num_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

cat_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

full_pipeline = ColumnTransformer([
    ("num", num_pipeline, num_features),
    ("cat", cat_pipeline, cat_features)
])


models = {
    "LogisticRegression": Pipeline([
        ("prep", full_pipeline),
        ("clf", LogisticRegression(max_iter=2000, random_state=42))
    ]),
    "RandomForest": Pipeline([
        ("prep", full_pipeline),
        ("clf", RandomForestClassifier(random_state=42))
    ]),
}

for name, pipe in models.items():
    scores = cross_val_score(pipe, X, y, cv=10, scoring="accuracy")
    print(f"{name}: accuracy = {scores.mean():.4f} (+/- {scores.std():.4f})")


param_grid = {
    "clf__n_estimators": [100, 200, 300],
    "clf__max_depth": [None, 8, 12, 16],
    "clf__min_samples_split": [2, 5, 10],
}

rf_pipeline = Pipeline([
    ("prep", full_pipeline),
    ("clf", RandomForestClassifier(random_state=42))
])

grid_search = GridSearchCV(rf_pipeline, param_grid, cv=5, scoring="accuracy", n_jobs=-1)
grid_search.fit(X, y)

print("Лучшие параметры:", grid_search.best_params_)
print("Лучшая accuracy (CV):", grid_search.best_score_)

best_model = grid_search.best_estimator_
predictions = best_model.predict(X_test_final)

print(predictions[:10])
print(type(predictions))