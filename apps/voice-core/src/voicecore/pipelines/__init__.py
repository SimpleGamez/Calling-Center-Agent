from .agent import AgentConfig, AgentHandler
from .echo import EchoHandler

#: pipelines that need no shared engines
PIPELINES = {"echo": lambda info: EchoHandler()}

#: pipelines that load ML models (built in create_app around a SpeechHost)
MODEL_PIPELINES: set[str] = {"agent"}

__all__ = ["MODEL_PIPELINES", "PIPELINES", "AgentConfig", "AgentHandler", "EchoHandler"]
