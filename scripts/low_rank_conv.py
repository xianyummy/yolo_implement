"""Factor large dense convolutions while preserving YOLOP feature dimensions."""

import heapq

import torch
from torch import nn


class LowRankConv(nn.Sequential):
    def __init__(self, conv, rank):
        super().__init__()
        self.reduce = nn.Conv2d(
            conv.in_channels, rank, conv.kernel_size, conv.stride, conv.padding,
            conv.dilation, bias=False, padding_mode=conv.padding_mode,
        )
        self.expand = nn.Conv2d(rank, conv.out_channels, 1, bias=conv.bias is not None)
        self.train(conv.training)


def get_block(model, name):
    return model.get_submodule(name)


@torch.no_grad()
def shrink_convolutions(model, max_parameters):
    from lib.models.common import Conv

    total = sum(p.numel() for p in model.parameters())
    candidates = {}
    choices = []
    for name, block in model.named_modules():
        if not isinstance(block, Conv) or type(block.conv) is not nn.Conv2d:
            continue
        conv = block.conv
        if conv.groups != 1 or conv.weight.numel() < 32768:
            continue
        weight = conv.weight.detach().float().flatten(1)
        values, basis = torch.linalg.eigh(weight @ weight.T)
        values = values.flip(0).clamp_min_(0).tolist()
        basis = basis.flip(1).contiguous()
        cost = sum(weight.shape)
        rank = min(weight.shape)
        original = weight.numel()
        minimum = min(rank, max(8, rank // 8))
        energy = sum(values)
        candidates[name] = (conv, weight, basis, values, cost, minimum, energy)
        heapq.heappush(choices, (0.0, name, rank, original))

    ranks = {}
    while total > max_parameters and choices:
        _, name, rank, previous_cost = heapq.heappop(choices)
        _, _, _, values, cost, minimum, energy = candidates[name]
        next_rank = rank - 1
        if next_rank < minimum:
            continue
        # The first reduction also pays for the expansion convolution.
        if name not in ranks:
            next_rank = min(next_rank, (previous_cost - 1) // cost)
            if next_rank < minimum:
                continue
            lost = sum(values[next_rank:])
            priority = lost / max(1e-12, energy) / (previous_cost - next_rank * cost)
            heapq.heappush(choices, (priority, name, next_rank + 1, previous_cost))
            ranks[name] = None
            continue
        new_cost = next_rank * cost
        total -= previous_cost - new_cost
        ranks[name] = next_rank
        if next_rank > minimum:
            priority = values[next_rank - 1] / max(1e-12, energy) / cost
            heapq.heappush(choices, (priority, name, next_rank, new_cost))

    if total > max_parameters:
        raise ValueError(f"Parameter limit {max_parameters:,} exceeds supported compression; reached {total:,}.")
    used = {}
    for name, rank in ranks.items():
        if rank is None:
            continue
        original, weight, basis, values, _, _, energy = candidates[name]
        replacement = LowRankConv(original, rank)
        top = basis[:, :rank]
        scale = torch.tensor(values[:rank]).clamp_min_(1e-16).pow_(0.25)
        replacement.reduce.weight.copy_(((top.T @ weight) / scale[:, None]).reshape_as(replacement.reduce.weight))
        replacement.expand.weight.copy_((top * scale[None]).reshape_as(replacement.expand.weight))
        if original.bias is not None:
            replacement.expand.bias.copy_(original.bias)
        get_block(model, name).conv = replacement
        used[name] = {"rank": rank, "energy": sum(values[:rank]) / energy}
    assert sum(p.numel() for p in model.parameters()) == total
    return used


def restore_low_rank_convs(model, state):
    suffix = ".conv.reduce.weight"
    for key, weight in state.items():
        if key.endswith(suffix):
            block = get_block(model, key[:-len(suffix)])
            block.conv = LowRankConv(block.conv, weight.shape[0])
    # These P5 CSP projections are bare convolutions without a Conv/BN wrapper.
    p5 = model.model[23]
    for name in ("cv2", "cv3"):
        key = f"model.23.{name}.reduce.weight"
        if key in state:
            setattr(p5, name, LowRankConv(getattr(p5, name), state[key].shape[0]))
