"""Reinvest unused parameter budget in the lane entry convolution."""

import argparse
from pathlib import Path

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--student", type=Path, required=True)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--extra-rank", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(4)
    checkpoint = torch.load(args.student, map_location="cpu", weights_only=True)
    teacher = torch.load(args.teacher, map_location="cpu", weights_only=True)["state_dict"]
    state = checkpoint["state_dict"]
    reduce_key = "model.34.conv.reduce.weight"
    expand_key = "model.34.conv.expand.weight"
    reduce = state[reduce_key]
    expand = state[expand_key]
    residual = teacher["model.34.conv.weight"].flatten(1) - expand.flatten(1) @ reduce.flatten(1)
    _, vectors = torch.linalg.eigh(residual @ residual.T)
    if not 0 < args.extra_rank <= vectors.shape[1]:
        raise ValueError("Extra rank is outside the supported range.")
    directions = vectors[:, -args.extra_rank:].T @ residual
    directions = torch.nn.functional.normalize(directions, dim=1).reshape(-1, *reduce.shape[1:])
    state[reduce_key] = torch.cat((reduce, directions), dim=0)
    # Keep the original student function at initialization while enabling the new basis to learn.
    neutral = expand.new_zeros(expand.shape[0], args.extra_rank, *expand.shape[2:])
    state[expand_key] = torch.cat((expand, neutral), dim=1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, args.out)
    print(f"Lane convolution rank: {reduce.shape[0]} -> {state[reduce_key].shape[0]}")


if __name__ == "__main__":
    main()
