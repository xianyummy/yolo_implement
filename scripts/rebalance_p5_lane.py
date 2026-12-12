"""Move rank from detection-only P5 convolutions to the lane feature path."""

import argparse
import json
from pathlib import Path

import torch


RANKS = {
    "model.21": 12,
    "model.23.cv1": 16,
    "model.23.cv4": 32,
    "model.23.m.0.cv2": 12,
    "model.5": 48,
    "model.34": 64,
}
PROJECTION_RANKS = {"model.23.cv2": 64, "model.23.cv3": 64, "model.23.cv4": 32,
                    "model.5": 48, "model.34": 64}
ORIGINAL_PARAMETERS = 7_940_846
SOURCE_PARAMETERS = 3_958_510


def reduce_rank(reduce, expand, rank):
    # SVD the product in the small rank space without constructing a dense kernel.
    q_out, r_out = torch.linalg.qr(expand.flatten(1), mode="reduced")
    q_in, r_in = torch.linalg.qr(reduce.flatten(1).T, mode="reduced")
    u, singular, vh = torch.linalg.svd(r_out @ r_in.T, full_matrices=False)
    scale = singular[:rank].sqrt()
    smaller_reduce = (vh[:rank] @ q_in.T) * scale[:, None]
    smaller_expand = (q_out @ u[:, :rank]) * scale[None, :]
    retained = singular[:rank].square().sum() / singular.square().sum()
    return smaller_reduce.reshape(rank, *reduce.shape[1:]), smaller_expand[:, :, None, None], retained.item()


def expand_rank(reduce, expand, dense_reference, rank):
    n_extra = rank - reduce.shape[0]
    residual = dense_reference.flatten(1) - expand.flatten(1) @ reduce.flatten(1)
    values, basis = torch.linalg.eigh(residual @ residual.T)
    directions = basis[:, -n_extra:]
    scale = values[-n_extra:].clamp_min(1e-16).pow(0.25)
    added_reduce = ((directions.T @ residual) / scale[:, None]).reshape(n_extra, *reduce.shape[1:])
    added_expand = (0.15 * directions * scale[None, :])[:, :, None, None]
    return torch.cat((reduce, added_reduce)), torch.cat((expand, added_expand), dim=1)


def factor_projection(weight, rank):
    u, singular, vh = torch.linalg.svd(weight.flatten(1), full_matrices=False)
    scale = singular[:rank].sqrt()
    reduce = (vh[:rank] * scale[:, None])[:, :, None, None]
    expand = (u[:, :rank] * scale[None, :])[:, :, None, None]
    retained = singular[:rank].square().sum() / singular.square().sum()
    return reduce, expand, retained.item()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--student", type=Path, required=True)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--p5-projections", action="store_true", help="compress the P5 CSP projections instead of the 3x3 convolutions")
    args = parser.parse_args()
    torch.set_num_threads(4)
    checkpoint = torch.load(args.student, map_location="cpu", weights_only=True)
    student = checkpoint["state_dict"]
    teacher = torch.load(args.teacher, map_location="cpu", weights_only=True)["state_dict"]
    layers = {}
    ranks = PROJECTION_RANKS if args.p5_projections else RANKS
    for name, rank in ranks.items():
        if name in ("model.23.cv2", "model.23.cv3"):
            projection = student.pop(f"{name}.weight")
            reduce_key, expand_key = f"{name}.reduce.weight", f"{name}.expand.weight"
            old_rank = min(projection.shape[:2])
            old_params = projection.numel()
            new_reduce, new_expand, retained = factor_projection(projection, rank)
        else:
            reduce_key = f"{name}.conv.reduce.weight"
            expand_key = f"{name}.conv.expand.weight"
            reduce, expand = student[reduce_key], student[expand_key]
            old_rank = reduce.shape[0]
            old_params = reduce.numel() + expand.numel()
            if rank < old_rank:
                new_reduce, new_expand, retained = reduce_rank(reduce, expand, rank)
            else:
                new_reduce, new_expand = expand_rank(reduce, expand, teacher[f"{name}.conv.weight"], rank)
                retained = None
        student[reduce_key], student[expand_key] = new_reduce, new_expand
        layers[name] = {"old_rank": old_rank, "new_rank": rank,
                        "parameter_delta": new_reduce.numel() + new_expand.numel() - old_params,
                        "previous_kernel_energy_retained": retained}
    total = SOURCE_PARAMETERS + sum(layer["parameter_delta"] for layer in layers.values())
    if 2 * total >= ORIGINAL_PARAMETERS:
        raise ValueError(f"Rank allocation exceeds half the baseline parameter count: {total:,}")
    report = {"original_parameters": ORIGINAL_PARAMETERS, "previous_student_parameters": SOURCE_PARAMETERS,
              "rebalanced_parameters": total, "rank_changes": layers,
              "previous_student_checkpoint": args.student.name, "teacher_checkpoint": args.teacher.name}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, args.out)
    args.out.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
