"""The league's tables as the registries of running leagues have them: the
players' side an enum of Whitechapel's sides, the matches' columns named after
Jack and the police. A test writes a registry with these and reads it with
the current models (tests/integration/test_old_registry.py). One class per file."""

from tests.integration.old_models.old_base import OldBase
from tests.integration.old_models.old_match import OldMatch
from tests.integration.old_models.old_player import OldPlayer

__all__ = ["OldBase", "OldMatch", "OldPlayer"]
