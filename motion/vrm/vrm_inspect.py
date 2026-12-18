"""Read humanoid and expression capabilities directly from a VRM/GLB file."""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .constants import VRM0_THUMB_TO_VRM1


@dataclass(frozen=True)
class VrmCapabilities:
    path: str | None
    spec_version: str
    bones: frozenset[str]
    expressions: frozenset[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "specVersion": self.spec_version,
            "boneCount": len(self.bones),
            "bones": sorted(self.bones),
            "expressionCount": len(self.expressions),
            "expressions": sorted(self.expressions),
        }


def inspect_vrm(path: str | Path) -> VrmCapabilities:
    path = Path(path).expanduser().resolve()
    document = _read_glb_json(path)
    extensions = document.get("extensions", {})
    if "VRMC_vrm" in extensions:
        vrm = extensions["VRMC_vrm"]
        bones = frozenset(vrm.get("humanoid", {}).get("humanBones", {}).keys())
        expressions = vrm.get("expressions", {})
        names = set(expressions.get("preset", {}).keys())
        names.update(expressions.get("custom", {}).keys())
        return VrmCapabilities(str(path), "1.0", bones, frozenset(names))

    if "VRM" in extensions:
        vrm = extensions["VRM"]
        raw_bones = {
            item.get("bone")
            for item in vrm.get("humanoid", {}).get("humanBones", [])
            if isinstance(item, dict) and item.get("bone")
        }
        bones = frozenset(VRM0_THUMB_TO_VRM1.get(name, name) for name in raw_bones)
        groups = vrm.get("blendShapeMaster", {}).get("blendShapeGroups", [])
        names = {
            str(group.get("presetName") or group.get("name"))
            for group in groups
            if isinstance(group, dict) and (group.get("presetName") or group.get("name"))
        }
        return VrmCapabilities(str(path), "0.x", bones, frozenset(names))

    raise ValueError(f"{path} is GLB data but has no VRM extension")


def _read_glb_json(path: Path) -> dict[str, Any]:
    data = path.read_bytes()
    if len(data) < 20:
        raise ValueError(f"{path} is too short to be a GLB/VRM file")
    magic, version, total_length = struct.unpack_from("<4sII", data, 0)
    if magic != b"glTF" or version != 2:
        raise ValueError(f"{path} is not a GLB 2.0 file")
    if total_length > len(data):
        raise ValueError(f"{path} contains a truncated GLB payload")
    chunk_length, chunk_type = struct.unpack_from("<II", data, 12)
    if chunk_type != 0x4E4F534A:
        raise ValueError(f"{path} does not start with a JSON GLB chunk")
    payload = data[20 : 20 + chunk_length].decode("utf-8").rstrip(" \x00")
    document = json.loads(payload)
    if not isinstance(document, dict):
        raise ValueError(f"{path} GLB JSON root is not an object")
    return document
