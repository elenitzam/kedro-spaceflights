
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_regression


def scale_features(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame
) -> tuple:
    """Standardises the training and testing features."""

    scaler = StandardScaler()

    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train),
        columns=X_train.columns,
        index=X_train.index
    )

    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test),
        columns=X_test.columns,
        index=X_test.index
    )

    return X_train_scaled, X_test_scaled


def select_features(
    X_train_scaled: pd.DataFrame,
    X_test_scaled: pd.DataFrame,
    y_train: pd.Series
) -> tuple:
    """Selects the five most relevant features for price prediction."""

    selector = SelectKBest(
        score_func=f_regression,
        k=min(5, X_train_scaled.shape[1])
    )

    selector.fit(X_train_scaled, y_train)

    selected_columns = X_train_scaled.columns[
        selector.get_support()
    ]

    X_train_selected = X_train_scaled[selected_columns]
    X_test_selected = X_test_scaled[selected_columns]

    return X_train_selected, X_test_selected


