from .echo import EchoHandler

PIPELINES = {"echo": lambda info: EchoHandler()}

__all__ = ["PIPELINES", "EchoHandler"]
