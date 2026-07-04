"""REGISTRY / FACTORY PATTERN: single source of truth for active agents.
Orchestrator asks the registry; it never imports agents directly.
"""
from app.agents.base import BaseAgent
from app.agents.velocity import VelocityAgent
from app.agents.geo import GeoAgent
from app.agents.device import DeviceAgent
from app.agents.graph import GraphAgent
from app.agents.behavior import BehaviorAgent

_agents: list[BaseAgent] | None = None


def get_agents() -> list[BaseAgent]:
    global _agents
    if _agents is None:
        _agents = [VelocityAgent(), GeoAgent(), DeviceAgent(),
                   GraphAgent(), BehaviorAgent()]
    return _agents
