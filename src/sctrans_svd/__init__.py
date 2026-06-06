from .config import ExperimentConfig

__all__ = ["ExperimentConfig", "run_dataset_cv"]


def __getattr__(name: str):
    if name == "run_dataset_cv":
        from .pipeline import run_dataset_cv

        return run_dataset_cv
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
