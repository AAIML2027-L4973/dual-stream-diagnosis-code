"""Tier B exploratory ablations (Phases 153-159, D-33) as exact, testable variants.

Every model variant is the full SwinFusion++ graph with ONE declared change made by
swapping a module's class for a subclass that differs only in forward(); parameters,
widths and state-dict keys are identical to the full model (tests enforce this):
- one_directional: S<-V only; the temporal stream receives no cross-attention update.
- no_gate: all 16 tanh(gate) multipliers replaced by the constant 1.0.
- no_agreement: |X-Y| and X*Y evidence branches replaced by same-shape zeros.
- stages_34_only: Stages 1-2 read raw aligned/projected tensors (no TLBG-HCA update).
Preprocessing variants keep the full model and change one data factor only:
- gamma_on: clip-level I^(1/2) when clip BT.709 luminance < a trigger frozen from
  FF++ C23 TRAINING clips (D-08), applied to train and validation clips alike.
- randaugment_off: training augmentation disabled (configs/data/randaugment_ablation_off.yaml).
All variants: FF++ C23, BO-selected C23 training parameters, one exploratory seed.
"""
import torch

from swinfusionpp.models.gated_updates import GatedStageUpdates
from swinfusionpp.models.stage_readout import StageEvidenceReadout, IdentityUpdates, StageFusionReadout

MODEL_VARIANTS = ('one_directional', 'no_gate', 'no_agreement', 'stages_34_only')
DATA_VARIANTS = ('gamma_on', 'randaugment_off')
PHASES = {'one_directional': 154, 'no_gate': 155, 'no_agreement': 156, 'stages_34_only': 157, 'gamma_on': 158, 'randaugment_off': 159}
SEED = 260901


class OneDirectionalUpdates(GatedStageUpdates):
    def forward(self, spatial, video):
        a, _ = self.attention(spatial, video)
        x = spatial+torch.tanh(self.alpha)*a
        y = video  # no cross-stream attention update for temporal tokens
        return x+torch.tanh(self.gamma_spatial)*self.ffn_spatial(x), y+torch.tanh(self.gamma_video)*self.ffn_video(y)


class NoGateUpdates(GatedStageUpdates):
    def forward(self, spatial, video):
        a, b = self.attention(spatial, video)
        x = spatial+a
        y = video+b
        return x+self.ffn_spatial(x), y+self.ffn_video(y)


class NoAgreementReadout(StageEvidenceReadout):
    def pooled_evidence(self, spatial, video):
        if spatial.shape[2] != self.dimension:
            raise ValueError('evidence_dimension_mismatch')
        zeros = torch.zeros_like(spatial)
        evidence = torch.cat((spatial, video, zeros, zeros), dim=2)
        tokens = self.norm(evidence.permute(0, 1, 3, 4, 2).flatten(1, 3))
        return torch.cat((tokens.mean(dim=1), tokens.amax(dim=1)), dim=-1)


class BypassUpdates(GatedStageUpdates):
    """Stages 1-2 of stages_34_only: parameters retained, update bypassed."""
    def forward(self, spatial, video):
        return spatial, video


def build_variant(name):
    from swinfusionpp.models.full_model import SwinFusionModel
    model = SwinFusionModel('full')
    if name not in MODEL_VARIANTS+DATA_VARIANTS:
        raise ValueError('unknown_tier_b_variant')
    for index, stage in enumerate(model.stages):
        if not isinstance(stage, StageFusionReadout) or not isinstance(stage.updates, GatedStageUpdates):
            raise ValueError('full_graph_required')
        if name == 'one_directional':
            stage.updates.__class__ = OneDirectionalUpdates
        elif name == 'no_gate':
            stage.updates.__class__ = NoGateUpdates
        elif name == 'no_agreement':
            stage.readout.__class__ = NoAgreementReadout
        elif name == 'stages_34_only' and index < 2:
            stage.updates.__class__ = BypassUpdates
    model.tier_b_variant = name
    return model


def gamma_clip(rgb, trigger):
    """rgb: (16,H,W,3) uint8 clip -> clip-level gamma per D-08 (one decision per clip)."""
    from swinfusionpp.data.low_light import apply_clip_level_gamma
    frames, decision = apply_clip_level_gamma(list(rgb), enabled=True, luminance_trigger=trigger)
    import numpy as np
    return np.stack(frames), decision
