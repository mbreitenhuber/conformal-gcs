"""Recursive-planning examples. Importing this package registers every example in `base.EXAMPLES`."""
from . import key_carried, two_keys  # noqa: F401  (registration side effects)
from . import generated  # noqa: F401  (examples saved from the Maze Sketchpad)
from .base import EXAMPLES, RecursiveExample, get_example  # noqa: F401
