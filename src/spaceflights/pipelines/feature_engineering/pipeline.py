
from kedro.pipeline import Node, Pipeline

from .nodes import scale_features, select_features


def create_pipeline(**kwargs) -> Pipeline:
    return Pipeline(
        [
            Node(
                func=scale_features,
                inputs=["X_train", "X_test"],
                outputs=["X_train_scaled", "X_test_scaled"],
                name="scale_features_node",
                tags=["fe"],
            ),
            Node(
                func=select_features,
                inputs=["X_train_scaled", "X_test_scaled", "y_train"],
                outputs=["X_train_selected", "X_test_selected"],
                name="select_features_node",
                tags=["fe"],
            ),
        ]
    )
