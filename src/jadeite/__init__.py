"""Jadeite, a riichi mahjong bot."""

from importlib.metadata import version

from jadeite.agent import JadeiteAgent

__version__ = version("jadeite")
__all__ = ["JadeiteAgent"]
