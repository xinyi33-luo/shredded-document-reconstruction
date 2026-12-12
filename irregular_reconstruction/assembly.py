"""Bounded beam search over pairwise rigid placements, rejecting mask overlap."""

from dataclasses import dataclass

import numpy as np

from .common import raster
from .matching import placement_stats


@dataclass
class State:
    poses: dict
    layers: dict
    score: float


def state_key(poses):
    return tuple((name, tuple(matrix[:2].ravel())) for name, matrix in sorted(poses.items()))


def assemble(pieces, matches, beam_width=4, expansion_limit=80, color_weight=3.0,
             min_contact=6, progress=None):
    if beam_width < 1 or expansion_limit < 1:
        raise ValueError("beam_width and expansion_limit must be positive")
    by_id = {piece.id: piece for piece in pieces}
    anchor = max(pieces, key=lambda piece: int(piece.mask.sum()))
    pose = np.eye(3, dtype=np.int64)
    beam = [State({anchor.id: pose}, {anchor.id: raster(anchor, pose)}, 0.0)]
    outgoing = {piece.id: [] for piece in pieces}
    for match in matches:
        outgoing[match.target].append(match)
    for options in outgoing.values():
        options.sort(key=lambda match: -match.score)
    stalled = []
    for depth in range(1, len(pieces)):
        expanded = {}
        for state in beam:
            proposals = []
            seen = set()
            for target, target_pose in state.poses.items():
                for match in outgoing[target]:
                    if match.source in state.poses:
                        continue
                    candidate_pose = target_pose @ match.transform
                    key = (match.source, tuple(candidate_pose[:2].ravel()))
                    if key in seen:
                        continue
                    seen.add(key)
                    proposals.append((match.score, match.source, candidate_pose))
            proposals.sort(key=lambda item: -item[0])
            accepted = 0
            for _, name, candidate_pose in proposals[:expansion_limit]:
                candidate_layer = raster(by_id[name], candidate_pose)
                contact, gain = 0, 0.0
                valid = True
                for layer in state.layers.values():
                    overlap, edges, score = placement_stats(layer, candidate_layer, color_weight)
                    if overlap:
                        valid = False
                        break
                    contact += edges
                    gain += score
                if not valid or contact < min_contact:
                    continue
                poses = {**state.poses, name: candidate_pose}
                key = state_key(poses)
                next_state = State(poses, {**state.layers, name: candidate_layer}, state.score + gain)
                if key not in expanded or expanded[key].score < next_state.score:
                    expanded[key] = next_state
                accepted += 1
            if accepted == 0:
                stalled.append(state)
        if not expanded:
            break
        beam = sorted(expanded.values(), key=lambda state: -state.score)[:beam_width]
        if progress:
            progress(depth + 1, len(pieces), beam[0].score)
    best = max(beam + stalled, key=lambda state: (len(state.poses), state.score))
    unplaced = sorted(set(by_id) - set(best.poses))
    return best.poses, {
        "status": "complete" if not unplaced else "partial",
        "anchor": anchor.id, "placed_count": len(best.poses), "total_count": len(pieces),
        "unplaced": unplaced, "objective": best.score,
        "note": "complete means all pieces placed; correctness requires separate evaluation",
    }
