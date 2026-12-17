"""Calibration datasets of the open-loop examples, cached to disk: "key_door" (two jointly calibrated drifting
obstacles), "uncertain_key_room" and "two_key_two_door_room_joint" (calibrated key positions). Loading a missing or
stale dataset raises; regenerate with

    python -m examples.toy_example.generate_datasets
"""
from __future__ import annotations

import hashlib
import json
import pickle
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
import numpy as np

from conformal_gcs.conformal.key_region import KEY_MARGIN

from .key_door_scenario import (
    L_FWD as KEY_DOOR_L_FWD,
    MAX_DRIFT_SPEED,
    OBSTACLE_A_CAL_CFG,
    OBSTACLE_A_SCENARIO,
    OBSTACLE_B_CAL_CFG,
    OBSTACLE_B_SCENARIO,
    KeyDoorPipelineResult,
    run_key_door_pipeline,
)
from .scenario import CLUSTERING_BANDWIDTH
from .uncertain_key_scenario import UncertainKeyPipelineResult
from .uncertain_key_room_scenario import (
    KEY_CAL_CFG as KEY_ROOM_CAL_CFG,
    KEY_FOOTPRINT_RADIUS as KEY_ROOM_FOOTPRINT_RADIUS,
    KEY_MAX_DRIFT_SPEED as KEY_ROOM_MAX_DRIFT_SPEED,
    KEY_SCENARIO as KEY_ROOM_SCENARIO,
    run_uncertain_key_room_pipeline,
)
from .two_key_two_door_room_joint_scenario import (
    KEY_A_CAL_CFG as JOINT_KEY_A_CAL_CFG,
    KEY_A_FOOTPRINT_RADIUS as JOINT_KEY_A_FOOTPRINT_RADIUS,
    KEY_A_MAX_DRIFT_SPEED as JOINT_KEY_A_MAX_DRIFT_SPEED,
    KEY_A_SCENARIO as JOINT_KEY_A_SCENARIO,
    KEY_B_CAL_CFG as JOINT_KEY_B_CAL_CFG,
    KEY_B_FOOTPRINT_RADIUS as JOINT_KEY_B_FOOTPRINT_RADIUS,
    KEY_B_MAX_DRIFT_SPEED as JOINT_KEY_B_MAX_DRIFT_SPEED,
    KEY_B_SCENARIO as JOINT_KEY_B_SCENARIO,
    TwoKeyTwoDoorJointPipelineResult,
    run_two_key_two_door_room_joint_pipeline,
)

# bumped whenever the construction changes, so older pickles are reported as stale
CONSTRUCTION_VERSION = f"v3-option3-joint-pointbridge-keymargin{KEY_MARGIN}"

DATASET_DIR = Path(__file__).resolve().parent / "datasets"
KEY_DOOR_DATASET_PATH = DATASET_DIR / "key_door.pkl"
UNCERTAIN_KEY_ROOM_DATASET_PATH = DATASET_DIR / "uncertain_key_room.pkl"
TWO_KEY_TWO_DOOR_ROOM_JOINT_DATASET_PATH = DATASET_DIR / "two_key_two_door_room_joint.pkl"



def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if hasattr(obj, "__dict__"):
        # non-dataclass objects (e.g. a MeanShiftClustering instance): class name and attributes
        return {"__class__": type(obj).__name__, **vars(obj)}
    raise TypeError(f"cannot fingerprint object of type {type(obj)}")


def _fingerprint(*parts: Any) -> str:
    """Stable hash of the inputs of a dataset (plain dicts, lists, arrays, scalars), to detect a stale cache."""
    payload = json.dumps(parts, default=_json_default, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _key_door_fingerprint() -> str:
    # the fitted clustering object is replaced by a placeholder (bandwidth fingerprinted separately); key and door
    # boxes are not cached, so they are not fingerprinted
    cal_cfg_a = asdict(OBSTACLE_A_CAL_CFG)
    cal_cfg_a["clustering"] = "meanshift"
    cal_cfg_b = asdict(OBSTACLE_B_CAL_CFG)
    cal_cfg_b["clustering"] = "meanshift"
    return _fingerprint(
        asdict(OBSTACLE_A_SCENARIO), cal_cfg_a,
        asdict(OBSTACLE_B_SCENARIO), cal_cfg_b,
        MAX_DRIFT_SPEED, KEY_DOOR_L_FWD, CLUSTERING_BANDWIDTH, "joint", CONSTRUCTION_VERSION,
    )


def _uncertain_key_room_fingerprint() -> str:
    # clustering placeholder as above; walls and door are not cached
    cal_cfg_dict = asdict(KEY_ROOM_CAL_CFG)
    cal_cfg_dict["clustering"] = "meanshift"
    return _fingerprint(
        asdict(KEY_ROOM_SCENARIO), cal_cfg_dict, KEY_ROOM_MAX_DRIFT_SPEED,
        KEY_ROOM_FOOTPRINT_RADIUS, CLUSTERING_BANDWIDTH, CONSTRUCTION_VERSION,
    )


def _two_key_two_door_room_joint_fingerprint() -> str:
    # as above, for both keys
    cal_cfg_a = asdict(JOINT_KEY_A_CAL_CFG)
    cal_cfg_a["clustering"] = "meanshift"
    cal_cfg_b = asdict(JOINT_KEY_B_CAL_CFG)
    cal_cfg_b["clustering"] = "meanshift"
    return _fingerprint(
        asdict(JOINT_KEY_A_SCENARIO), cal_cfg_a, JOINT_KEY_A_MAX_DRIFT_SPEED,
        JOINT_KEY_A_FOOTPRINT_RADIUS,
        asdict(JOINT_KEY_B_SCENARIO), cal_cfg_b, JOINT_KEY_B_MAX_DRIFT_SPEED,
        JOINT_KEY_B_FOOTPRINT_RADIUS,
        CLUSTERING_BANDWIDTH, CONSTRUCTION_VERSION,
    )


@dataclass
class KeyDoorDataset:
    fingerprint: str
    pipeline: KeyDoorPipelineResult


@dataclass
class UncertainKeyRoomDataset:
    fingerprint: str
    pipeline: UncertainKeyPipelineResult


@dataclass
class TwoKeyTwoDoorRoomJointDataset:
    fingerprint: str
    pipeline: TwoKeyTwoDoorJointPipelineResult


def generate_key_door_dataset() -> None:
    """Runs `run_key_door_pipeline` and writes `KEY_DOOR_DATASET_PATH`."""
    print("Generating key-door dataset (joint Option 3 forward-only calibration of both obstacles)...")
    pipeline = run_key_door_pipeline()
    dataset = KeyDoorDataset(fingerprint=_key_door_fingerprint(), pipeline=pipeline)
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    with open(KEY_DOOR_DATASET_PATH, "wb") as f:
        pickle.dump(dataset, f)
    print(f"wrote {KEY_DOOR_DATASET_PATH}")


def load_key_door_dataset() -> KeyDoorDataset:
    if not KEY_DOOR_DATASET_PATH.exists():
        raise FileNotFoundError(
            f"{KEY_DOOR_DATASET_PATH} not found -- run "
            "`python -m examples.toy_example.generate_datasets` first."
        )
    with open(KEY_DOOR_DATASET_PATH, "rb") as f:
        dataset: KeyDoorDataset = pickle.load(f)
    current = _key_door_fingerprint()
    if dataset.fingerprint != current:
        raise RuntimeError(
            f"{KEY_DOOR_DATASET_PATH} is stale -- key_door_scenario.py changed "
            "since it was generated. Re-run `python -m examples.toy_example.generate_datasets`."
        )
    return dataset


def generate_uncertain_key_room_dataset() -> None:
    """Runs `run_uncertain_key_room_pipeline` once and writes
    `UNCERTAIN_KEY_ROOM_DATASET_PATH`."""
    print("Generating uncertain-key-room dataset (calibrates the key's position, then erodes it)...")
    pipeline = run_uncertain_key_room_pipeline()
    dataset = UncertainKeyRoomDataset(fingerprint=_uncertain_key_room_fingerprint(), pipeline=pipeline)
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    with open(UNCERTAIN_KEY_ROOM_DATASET_PATH, "wb") as f:
        pickle.dump(dataset, f)
    print(f"wrote {UNCERTAIN_KEY_ROOM_DATASET_PATH}")


def load_uncertain_key_room_dataset() -> UncertainKeyRoomDataset:
    if not UNCERTAIN_KEY_ROOM_DATASET_PATH.exists():
        raise FileNotFoundError(
            f"{UNCERTAIN_KEY_ROOM_DATASET_PATH} not found -- run "
            "`python -m examples.toy_example.generate_datasets` first."
        )
    with open(UNCERTAIN_KEY_ROOM_DATASET_PATH, "rb") as f:
        dataset: UncertainKeyRoomDataset = pickle.load(f)
    current = _uncertain_key_room_fingerprint()
    if dataset.fingerprint != current:
        raise RuntimeError(
            f"{UNCERTAIN_KEY_ROOM_DATASET_PATH} is stale -- uncertain_key_room_scenario.py changed "
            "since it was generated. Re-run `python -m examples.toy_example.generate_datasets`."
        )
    return dataset


def generate_two_key_two_door_room_joint_dataset() -> None:
    """Runs `run_two_key_two_door_room_joint_pipeline` (joint calibration of both keys) and writes
    `TWO_KEY_TWO_DOOR_ROOM_JOINT_DATASET_PATH`."""
    print("Generating two-key-two-door-room JOINT dataset (calibrates both keys' positions "
          "together, one shared quantile, then erodes each)...")
    pipeline = run_two_key_two_door_room_joint_pipeline()
    dataset = TwoKeyTwoDoorRoomJointDataset(fingerprint=_two_key_two_door_room_joint_fingerprint(), pipeline=pipeline)
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    with open(TWO_KEY_TWO_DOOR_ROOM_JOINT_DATASET_PATH, "wb") as f:
        pickle.dump(dataset, f)
    print(f"wrote {TWO_KEY_TWO_DOOR_ROOM_JOINT_DATASET_PATH}")


def load_two_key_two_door_room_joint_dataset() -> TwoKeyTwoDoorRoomJointDataset:
    if not TWO_KEY_TWO_DOOR_ROOM_JOINT_DATASET_PATH.exists():
        raise FileNotFoundError(
            f"{TWO_KEY_TWO_DOOR_ROOM_JOINT_DATASET_PATH} not found -- run "
            "`python -m examples.toy_example.generate_datasets` first."
        )
    with open(TWO_KEY_TWO_DOOR_ROOM_JOINT_DATASET_PATH, "rb") as f:
        dataset: TwoKeyTwoDoorRoomJointDataset = pickle.load(f)
    current = _two_key_two_door_room_joint_fingerprint()
    if dataset.fingerprint != current:
        raise RuntimeError(
            f"{TWO_KEY_TWO_DOOR_ROOM_JOINT_DATASET_PATH} is stale -- two_key_two_door_room_joint_scenario.py "
            "changed since it was generated. Re-run `python -m examples.toy_example.generate_datasets`."
        )
    return dataset


