"""Authorization Closure Graphs for tool-using agents."""

from .adapter import AuthorizationAdapter
from .core import AuthorizationClosureEngine, EffectRequest

__all__ = ["AuthorizationAdapter", "AuthorizationClosureEngine", "EffectRequest"]
