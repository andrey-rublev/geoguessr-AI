"""The models the bot can play with, each by a name, and which of them this computer has.

Scores are OpenGuessr points a round on held-out rounds, as the app guesses: with the look-alike
photos voting, before signs, the sun or the game's streak bonus.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .config import REPO
from .fetch import IMAGE_MODEL

MODELS = REPO / "models"


@dataclass(frozen=True)
class Brain:
    name: str
    title: str
    says: str
    file: str
    """In ``models/``."""
    backbone: str
    """The image model it sees through, which must be here too."""

    @property
    def path(self) -> Path:
        """Where it is, from the repository, as the bot runs: in WSL too."""
        return Path("models") / self.file

    def is_here(self) -> bool:
        """Whether it can play: a window closed during the download leaves part of what it
        needs, and the bot would then sit getting the rest with nothing to show for it."""
        if not (MODELS / self.file).exists():
            return False
        from huggingface_hub import try_to_load_from_cache

        weights = ("pytorch_model.bin", "model.safetensors")
        return any(isinstance(try_to_load_from_cache(self.backbone, name), str) for name in weights)


# Olympian grows with `geoguessr-ai train --model models/olympian.pt --shards ...`.
LINEUP = (
    Brain(
        "olympian",
        "Olympian",
        "The best: trained on 6.9 million photos, 2 million of them from Google Street View, and"
        " 21,000 rounds played. About 4,200 points a round.",
        "olympian.pt",
        IMAGE_MODEL,
    ),
    Brain(
        "demigod",
        "Demigod",
        "In between: trained on 4.9 million photos. About 4,000 points a round.",
        "demigod.pt",
        IMAGE_MODEL,
    ),
    Brain(
        "hero",
        "Hero",
        "The one the app downloads first. About 3,670 points a round.",
        "geoguessr.pt",
        IMAGE_MODEL,
    ),
)
DEFAULT = "hero"
BY_NAME = {brain.name: brain for brain in LINEUP}
OLD_NAMES = {"zeus": "demigod", "hermes": "hero"}
"""What the models were called before, as saved choices and commands may still say."""


def brain_name(text: object) -> str | None:
    """A model's name in the lineup from ``text``, which may be an old name, or None."""
    name = OLD_NAMES.get(str(text).lower(), str(text).lower())
    return name if name in BY_NAME else None


def model_path(text: str) -> Path:
    """A model's file from its name, like ``hero``, or a path to one."""
    name = brain_name(text)
    return Path(text) if name is None else BY_NAME[name].path
