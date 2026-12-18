"""Gate analysis - CPU checks of the pieces that do not need data or a GPU.

Run from the project root:  python -m pytest gate_analysis -q
These tests build only the fusion update modules, not the pretrained encoders.
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import gate_common as G  # noqa: E402  (also puts the project root and src on the path)

from scripts.tier_b_v020 import BypassUpdates, NoGateUpdates  # noqa: E402
from swinfusionpp.models.gated_updates import GATE_NAMES, GatedStageUpdates, named_gates  # noqa: E402


class FourStages(torch.nn.Module):
    """Stand-in with the same gate layout as the full model: 4 stages x 4 scalar gates."""
    def __init__(self):
        super().__init__()
        self.stages = torch.nn.ModuleList(GatedStageUpdates(d, d // 32) for d in (64, 128, 256, 256))
        self.head = torch.nn.Linear(8, 1)


def base_groups(model, config):
    decay = [p for p in model.parameters() if p.ndim > 1]
    no_decay = [p for p in model.parameters() if p.ndim <= 1]
    return [dict(params=decay, lr=config['new_lr'], weight_decay=0.05, name='new_decay'),
            dict(params=no_decay, lr=config['new_lr'], weight_decay=0.0, name='new_no_decay')]


def test_gate_group_holds_exactly_the_sixteen_gates():
    model = FourStages()
    groups = G.gate_optimizer_groups(base_groups)(model, dict(new_lr=1e-4, gate_lr_multiplier=30.0))
    gates = [g for g in groups if g['name'] == 'gates_no_decay']
    assert len(gates) == 1 and len(gates[0]['params']) == 16
    assert abs(gates[0]['lr'] - 3e-3) < 1e-12 and gates[0]['weight_decay'] == 0.0
    assert {id(p) for p in gates[0]['params']} == {id(p) for _, p in named_gates(model)}
    covered = [id(p) for g in groups for p in g['params']]
    assert len(covered) == len(set(covered)) == len(list(model.parameters()))


def test_multiplier_one_leaves_the_original_groups_untouched():
    model = FourStages()
    groups = G.gate_optimizer_groups(base_groups)(model, dict(new_lr=1e-4))
    assert [g['name'] for g in groups] == ['new_decay', 'new_no_decay']


def test_gates_start_closed_and_the_block_is_an_identity_at_initialization():
    block = GatedStageUpdates(64, 2).eval()
    x, y = torch.randn(3, 49, 64), torch.randn(3, 49, 64)
    out_x, out_y = block(x, y)
    assert all(float(getattr(block, name)) == 0.0 for name in GATE_NAMES)
    assert torch.equal(out_x, x) and torch.equal(out_y, y)


def test_open_and_knockout_variants_share_parameters_and_differ_only_in_forward():
    block = GatedStageUpdates(64, 2).eval()
    keys = set(block.state_dict())
    x, y = torch.randn(2, 49, 64), torch.randn(2, 49, 64)
    block.__class__ = NoGateUpdates
    opened = block(x, y)
    assert set(block.state_dict()) == keys and not torch.equal(opened[0], x)
    block.__class__ = BypassUpdates
    closed = block(x, y)
    assert set(block.state_dict()) == keys and torch.equal(closed[0], x) and torch.equal(closed[1], y)


def test_knock_out_exchange_switches_every_stage():
    model = FourStages()
    model.stages = torch.nn.ModuleList(torch.nn.Module() for _ in range(4))
    for stage, d in zip(model.stages, (64, 128, 256, 256)):
        stage.updates = GatedStageUpdates(d, d // 32)
    assert G.knock_out_exchange(model) == 4
    assert all(isinstance(stage.updates, BypassUpdates) for stage in model.stages)
