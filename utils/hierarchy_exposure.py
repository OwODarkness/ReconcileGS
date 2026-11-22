import json
import math
import os
from pathlib import Path
from uuid import uuid4


def load_exposure_table(path):
    path = Path(path)
    try:
        table = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise FileNotFoundError(f"Missing exposure table: {path}") from error
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid exposure JSON: {path}") from error
    if not isinstance(table, dict) or not table:
        raise ValueError(f"Expected a non-empty exposure table: {path}")
    for camera, matrix in table.items():
        if not (
            isinstance(matrix, list) and len(matrix) == 3
            and all(isinstance(row, list) and len(row) == 4 for row in matrix)
            and all(type(value) in (int, float) and math.isfinite(value)
                    for row in matrix for value in row)
        ):
            raise ValueError(f"Invalid 3x4 exposure for {camera!r} in {path}")
    return table


def require_camera_exposures(table, camera_names, path):
    missing = sorted(set(camera_names) - table.keys())
    if missing:
        examples = ", ".join(missing[:5])
        raise ValueError(f"{path}: missing exposure for {len(missing)} cameras ({examples})")


def write_exposure_table(path, table):
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        temporary.write_text(json.dumps(table, allow_nan=False), encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
