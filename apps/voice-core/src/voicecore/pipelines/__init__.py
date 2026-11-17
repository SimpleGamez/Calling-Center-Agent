from .echo import EchoHandler

PIPELINES = {"echo": lambda info: EchoHandler()}

#: pipelines that load ML models; for these the model plan must fit the resource budget
MODEL_PIPELINES: set[str] = set()

__all__ = ["MODEL_PIPELINES", "PIPELINES", "EchoHandler"]
