"""Phase 153 (v020): freeze the four Tier B architectural definitions (D-33, A-11, A-12).

Runs the definition tests, writes per-variant model/training configs, parameter/graph
diffs against the full model, and the D-33 record. Requires Phases 48 and 152 PASSED.
"""
import json
import subprocess
import sys

from scripts.phase_common import ROOT, atomic_write_json, atomic_write_text, sha256_file, utc_now
from scripts.phase_freeze_io import immutable_yaml
from scripts.model_phase_record import begin, close
from scripts import tier_b_v020 as tier_b


def main():
    context_path = ROOT/'logs/execution/v020_contexts/phase153.json'
    if context_path.exists():
        context = json.loads(context_path.read_text())
    else:
        _, context = begin(153, [48, 152], [ROOT/'scripts/tier_b_v020.py', ROOT/'configs/experiments/deadline_decision_v020.json'])
        atomic_write_json(context_path, context)
    result = subprocess.run([sys.executable, '-m', 'unittest', 'tests.models.test_tier_b_definitions_v020'], cwd=ROOT, capture_output=True, text=True)
    log = ROOT/'logs/tests/tier_b_definitions_v020.txt'
    atomic_write_text(log, result.stdout+result.stderr)
    if result.returncode:
        raise ValueError('tier_b_definition_tests_failed')
    full = tier_b.build_variant('randaugment_off')  # data variant keeps the unchanged full graph
    reference = {k: list(v.shape) for k, v in full.state_dict().items()}
    diffs = {}
    for variant in tier_b.MODEL_VARIANTS:
        model = tier_b.build_variant(variant)
        keys = {k: list(v.shape) for k, v in model.state_dict().items()}
        changed = sorted({type(m).__name__ for m in model.modules()} - {type(m).__name__ for m in full.modules()})
        diffs[variant] = dict(state_dict_identical=keys == reference, parameters=sum(p.numel() for p in model.parameters()),
                              reference_parameters=sum(p.numel() for p in full.parameters()), replaced_module_classes=changed)
        immutable_yaml(ROOT/f'configs/models/ablations/{variant}.yaml', dict(variant=variant, definition='scripts/tier_b_v020.py',
            definition_sha256=sha256_file(ROOT/'scripts/tier_b_v020.py'), base_model='configs/models/swinfusionpp_full.yaml',
            changed_module_classes=changed, phase=tier_b.PHASES[variant]))
        immutable_yaml(ROOT/f'configs/training/ablations/{variant}.yaml', dict(variant=variant, condition='ffpp_c23',
            base_training_config='configs/training/bo_selected_v020_frozen/swinfusionpp_ffpp_c23.yaml', seed=tier_b.SEED,
            evidence_level='exploratory_single_seed', matched_budget='same frozen recipe, max 30 epochs, early stopping as principal runs'))
    if not all(d['state_dict_identical'] and d['parameters'] == d['reference_parameters'] for d in diffs.values()):
        raise ValueError('unintended_tier_b_parameter_change')
    diffpath = ROOT/'results/statistics/ablation_config_diffs.json'
    atomic_write_json(diffpath, dict(at=utc_now(), variants=diffs, skipped=dict(gamma_on=158, randaugment_off=159, reason='A-12 deadline')))
    d33 = ROOT/'docs/decisions/D-33-tier-b-mathematical-freeze.md'
    atomic_write_text(d33, '# D-33 (v020): Tier B definitions\n\n'
        '- one_directional (Phase 154): x = S + tanh(alpha)*Attn(S<-V); y = V (no cross-stream update for temporal tokens); FFN updates unchanged.\n'
        '- no_gate (Phase 155): all 16 tanh(gate) multipliers replaced by the constant 1.0; attention/FFN modules and widths unchanged.\n'
        '- no_agreement (Phase 156): |X-Y| and X*Y evidence branches replaced by same-shape zeros; LayerNorm/projection widths unchanged.\n'
        '- stages_34_only (Phase 157): Stages 1-2 read raw aligned/projected tensors (update bypassed, parameters retained); Stages 3-4 full TLBG-HCA.\n\n'
        'All variants: identical state-dict keys and parameter counts to the full model (tested), FF++ C23, BO-selected C23 training parameters, '
        'seed 260901, exploratory_single_seed. Gamma (158) and RandAugment (159) preprocessing ablations skipped under the four-day deadline (A-12); '
        'the D-08 gamma trigger evidence (results/statistics/tier_b_gamma_trigger_v020.json) is retained.\n')
    outputs = [d33, diffpath, log]+[ROOT/f'configs/models/ablations/{v}.yaml' for v in tier_b.MODEL_VARIANTS]
    close(context, goal='Freeze exact, tensor-preserving Tier B definitions before implementation/training.',
          commands=[sys.executable+' -m scripts.tier_b_freeze_v020'], decisions='D-33; A-11; A-12.',
          criteria=[dict(criterion=k, status='PASS', evidence=v) for k, v in [
              ('Exact definitions; only the declared factor differs', str(d33.relative_to(ROOT))),
              ('No unintended width/parameter/key change (tested)', str(diffpath.relative_to(ROOT))),
              ('Seed, budget and evidence label frozen per variant', 'configs/training/ablations/')]],
          outputs=outputs, measurements=diffs, risks='Single exploratory seed; descriptive evidence only.', handoff='Tier B training, Phases 154-157.')


if __name__ == '__main__':
    main()
