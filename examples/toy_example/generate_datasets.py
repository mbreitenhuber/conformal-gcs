"""Regenerates all cached toy-example datasets (key_door +
uncertain_key_room + two_key_two_door_room_joint). Run this explicitly
whenever scenario.py/CAL_CFG/L_FWD/
key_door_scenario.py/uncertain_key_scenario.py/
uncertain_key_room_scenario.py/two_key_two_door_room_joint_scenario.py
change -- every planning script in this directory (`run_key_door.py`,
`run_uncertain_key_room.py`,
`run_two_key_two_door_room_joint.py`) just loads whatever's on disk in
`examples/toy_example/datasets/` and never regenerates on its own (see
`datasets.py`'s module docstring for why).



Each generator is independent, so a single stale dataset can be rebuilt on
its own instead of paying for all of them -- e.g.
`python -c "from examples.toy_example.datasets import generate_key_door_dataset; generate_key_door_dataset()"`.

Run from the repo root:
    python -m examples.toy_example.generate_datasets
"""
from __future__ import annotations

from .datasets import (
    generate_key_door_dataset,
    generate_two_key_two_door_room_joint_dataset,
    generate_uncertain_key_room_dataset,
)


def main() -> None:
    generate_key_door_dataset()
    generate_uncertain_key_room_dataset()
    generate_two_key_two_door_room_joint_dataset()


if __name__ == "__main__":
    main()
