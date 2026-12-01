from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder


class NumericalImputer(BaseEstimator, TransformerMixin):

    def fit(self, X, y=None):
        self.overall_frontage_median_ = X["Lot.Frontage"].median()

        self.neighborhood_frontage_medians_ = (
            X.groupby("Neighborhood")["Lot.Frontage"].median()
        )

        self.medians_ = X.select_dtypes(
            include=["number"]
        ).median()

        return self

    def transform(self, X):
        X = X.copy()

        basement_columns = [
            "BsmtFin.SF.1",
            "BsmtFin.SF.2",
            "Total.Bsmt.SF",
            "Bsmt.Unf.SF",
            "Bsmt.Full.Bath",
            "Bsmt.Half.Bath"
        ]

        no_basement = X["Bsmt.Qual"].isna()

        X.loc[no_basement, basement_columns] = (
            X.loc[no_basement, basement_columns].fillna(0)
        )

        missing_frontage = X["Lot.Frontage"].isna()

        X.loc[missing_frontage, "Lot.Frontage"] = (
            X.loc[missing_frontage, "Neighborhood"]
            .map(self.neighborhood_frontage_medians_)
        )

        X["Lot.Frontage"] = X["Lot.Frontage"].fillna(
            self.overall_frontage_median_
        )

        numeric_columns = self.medians_.index

        X[numeric_columns] = X[numeric_columns].fillna(
            self.medians_
        )

        return X


def make_preprocessor(X_train):

    # Identify numerical and categorical columns
    numeric_features = X_train.select_dtypes(
        include=["number"]
    ).columns

    categorical_features = X_train.select_dtypes(
        exclude=["number"]
    ).columns

    # Numerical preprocessing
    numeric_transformer = Pipeline(steps=[
        ("scaler", StandardScaler())
    ])

    # Structural categorical features
    structural_categorical_features = [
        "Pool.QC",
        "Alley",
        "Fence",
        "Fireplace.Qu",
        "Misc.Feature",
        "Garage.Type",
        "Garage.Qual",
        "Garage.Finish",
        "Garage.Cond",
        "Bsmt.Qual",
        "Bsmt.Cond",
        "Bsmt.Exposure",
        "BsmtFin.Type.1",
        "BsmtFin.Type.2"
    ]

    structural_categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(
            strategy="constant",
            fill_value="None"
        )),
        ("onehot", OneHotEncoder(
            handle_unknown="ignore",
            drop="first"
        ))
    ])

    # Ordinary categorical features
    ordinary_categorical_features = [
        col for col in categorical_features
        if col not in structural_categorical_features
    ]

    ordinary_categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(
            handle_unknown="ignore",
            drop="first"
        ))
    ])

    # Combine the transformations
    column_transformer = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("structural_cat", structural_categorical_transformer,
             structural_categorical_features),
            ("ordinary_cat", ordinary_categorical_transformer,
             ordinary_categorical_features)
        ]
    )

    # Full preprocessing pipeline
    preprocessor = Pipeline(steps=[
        ("numerical_imputer", NumericalImputer()),
        ("column_transformer", column_transformer)
    ])

    return preprocessor
