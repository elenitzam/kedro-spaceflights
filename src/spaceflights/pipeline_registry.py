
"""Project pipelines."""

from kedro.pipeline import Pipeline

from spaceflights.pipelines import (
    data_processing,
    data_science,
    reporting,
    feature_engineering,
)


def register_pipelines() -> dict[str, Pipeline]:

    pipelines = {
        "data_processing": data_processing.create_pipeline(),
        "data_science": data_science.create_pipeline(),
        "reporting": reporting.create_pipeline(),
        "feature_engineering": feature_engineering.create_pipeline(),
    }

    pipelines["__default__"] = sum(pipelines.values())

    pipelines["fe"] = pipelines["feature_engineering"]

    return pipelines
