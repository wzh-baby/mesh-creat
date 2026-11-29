"""Rank verified object observations for reconstruction and keep independent evidence."""

import numpy as np


def choose_views(candidates, limit=3):
    """The anchor is a verified unobstructed observation. Prefer distinct calibrated cameras."""
    chosen = []
    remaining = list(candidates)
    while remaining and len(chosen) < limit:
        if not chosen:
            best = 0
        else:
            used = {v["camera"] for v in chosen}

            def rank(row, used=used):
                score = row.get("selection_score", 0)
                if row.get("world_to_camera") is not None:
                    direction = np.array(row["world_to_camera"])[2, :3]
                    separation = min(
                        1
                        - np.clip(
                            direction @ np.array(v["world_to_camera"])[2, :3], -1, 1
                        )
                        for v in chosen
                    )
                    score *= 1 + separation
                return row["camera"] not in used, score

            best = max(range(len(remaining)), key=lambda i: rank(remaining[i]))
        row = dict(remaining.pop(best))
        row["purpose"] = "whole_mesh"
        distinct = all(other["camera"] != row["camera"] for other in chosen)
        row["view_evidence"] = "camera_view" if distinct else "temporal_observation"
        row.setdefault("rotation_evidence", "unverified")
        chosen.append(row)
    return chosen, [{**r, "purpose": "verification"} for r in remaining]
