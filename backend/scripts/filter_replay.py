"""Review duplicate positions in a trusted replay buffer and optionally export a filtered copy."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from app.infra.config import ReplayConfig
from app.training.replay_buffer import MANIFEST_FORMAT, ReplayBuffer


def filter_replay(source: Path, keep: int, target_index: int | None, output: Path | None) -> int:
    if keep < 1:
        raise ValueError("Keep at least one sample per position")
    if output is not None and (output.exists() or output.with_name(output.name + ".d").exists()):
        raise FileExistsError(output)

    manifest = torch.load(source, map_location="cpu", weights_only=False)
    if not isinstance(manifest, dict) or manifest.get("format") != MANIFEST_FORMAT:
        raise ValueError(f"{source} is not a replay manifest")
    cfg = ReplayConfig(capacity=manifest["capacity"])
    buffer = ReplayBuffer.load_from_path(str(source), cfg=cfg, strict_missing_shards=True)
    if len(buffer) != manifest["size"]:
        raise ValueError("Replay sample count differs from the manifest")

    def rank(index):
        value, priority = float(buffer.values[index]), float(buffer._priorities[index])
        score = buffer._sample_importance_score(buffer.policies[index], value, priority)
        return score, abs(value), priority, int(buffer.uids[index])

    groups = buffer.state_hash_to_physicals.values()
    if target_index is not None:
        if not 0 <= target_index < len(buffer):
            raise ValueError("Target index is outside the replay buffer")
        state = buffer.states[buffer._logical_to_physical(target_index)]
        groups = [buffer.state_hash_to_physicals[buffer._hash_state_only(state)]]

    remove = set()
    for group in groups:
        if len(group) > keep:
            remove.update(sorted(group, key=rank, reverse=True)[keep:])

    if output is not None:
        indices = np.array([i for i in buffer._ordered_physical_indices() if i not in remove], dtype=np.int64)
        state = buffer._state_dict_from_physical_indices(indices, capacity=buffer.capacity, pos=0)
        del buffer
        filtered = ReplayBuffer.from_serialized(state, cfg=cfg)
        # New destination: every retained sample needs a shard, including old UIDs.
        filtered._last_saved_uid = 0
        filtered.save(str(output))
    return len(remove)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--keep", type=int, default=8)
    parser.add_argument("--target-index", type=int, help="Filter only positions matching this sample")
    parser.add_argument("--output", type=Path, help="Write a new buffer. Omit for a dry run.")
    args = parser.parse_args()
    count = filter_replay(args.source, args.keep, args.target_index, args.output)
    print(f"Samples selected for removal: {count}")


if __name__ == "__main__":
    main()
