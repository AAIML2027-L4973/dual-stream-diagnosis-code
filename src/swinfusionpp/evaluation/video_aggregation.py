"""Frozen seven-anchor arithmetic-logit aggregation with explicit failure coverage."""
from dataclasses import dataclass, asdict
import math
import re

from swinfusionpp.data.evidence_policy import REASON_CODES

INFERENCE_REASONS=('missing_required_clips','nonfinite_logit','inference_error')
_BATCH_SEAL=object()


@dataclass(frozen=True)
class EvaluationRun:
    model: str
    checkpoint_sha256: str
    seed: int
    condition: str
    partition: str
    split_sha256: str
    anchor_manifest_sha256: str
    contract_sha256: str
    anchor_decision_sha256: str

    def __post_init__(self):
        for name in ('checkpoint_sha256','split_sha256','anchor_manifest_sha256','contract_sha256','anchor_decision_sha256'):
            if not re.fullmatch('[0-9a-f]{64}',getattr(self,name)):raise ValueError('full_sha256_required:'+name)
        if not self.model or not self.condition or type(self.seed) is not int:raise ValueError('run_identity_required')
        if self.partition not in ('validation','test'):raise ValueError('frozen_evaluation_partition_required')


@dataclass(frozen=True)
class Anchor:
    index: int
    start: int
    clip_id: str


@dataclass(frozen=True)
class VideoPlan:
    dataset: str
    video_id: str
    label: int
    source_group: str
    analysis_status: str
    reason_code: str | None
    anchors: tuple[Anchor,...]

    def __post_init__(self):
        if not self.dataset or not self.video_id or not self.source_group or type(self.label) is not int or self.label not in (0,1):
            raise ValueError('video_identity_binary_label_group_required')
        if not isinstance(self.anchors,tuple) or any(not isinstance(a,Anchor) for a in self.anchors):raise TypeError('immutable_typed_anchor_tuple_required')
        if self.analysis_status=='preprocessing_failed':
            if self.reason_code not in REASON_CODES or self.anchors:raise ValueError('invalid_preprocessing_failure_plan')
        elif self.analysis_status=='analyzed':
            if self.reason_code is not None or len(self.anchors)!=7:raise ValueError('exactly_seven_locked_anchors_required')
            if {a.index for a in self.anchors}!=set(range(7)) or len({a.clip_id for a in self.anchors})!=7 or len({a.start for a in self.anchors})!=7:
                raise ValueError('duplicate_or_missing_locked_anchor')
            if any(type(a.index) is not int or type(a.start) is not int or a.start<0 or not a.clip_id for a in self.anchors):
                raise ValueError('invalid_anchor')
        else:raise ValueError('unknown_analysis_status')


@dataclass(frozen=True)
class ClipLogit:
    run: EvaluationRun
    dataset: str
    video_id: str
    anchor: Anchor
    logit: float


@dataclass(frozen=True)
class VideoPrediction:
    run: EvaluationRun
    plan: VideoPlan
    status: str
    reason_code: str | None
    clips: tuple[ClipLogit,...] | None
    video_logit: float | None
    model_score: float | None
    calibrated_probability: float | None
    temperature: float | None
    threshold: float | None
    predicted_class: int | None

    def to_dict(self):
        return dict(unit='video',run=asdict(self.run),dataset=self.plan.dataset,video_id=self.plan.video_id,
            label=self.plan.label,source_group=self.plan.source_group,analysis_status=self.status,reason_code=self.reason_code,
            clip_positions=[asdict(c.anchor) for c in self.clips] if self.clips is not None else None,
            clip_logits=[c.logit for c in self.clips] if self.clips is not None else None,
            video_logit=self.video_logit,model_score=self.model_score,calibrated_probability=self.calibrated_probability,
            temperature=self.temperature,threshold=self.threshold,predicted_class=self.predicted_class)


class VideoPredictionBatch:
    def __init__(self,records,seal):
        if seal is not _BATCH_SEAL:raise TypeError('only_aggregator_may_construct_video_batch')
        self._records=tuple(records)

    @property
    def records(self):return self._records

    def to_rows(self):return [r.to_dict() for r in self.records]


def sigmoid(value):
    if value>=0:return 1/(1+math.exp(-value))
    exponential=math.exp(value);return exponential/(1+exponential)


class VideoAggregator:
    def __init__(self,run,plans,*,temperature=None,threshold=None):
        if not isinstance(run,EvaluationRun):raise TypeError('EvaluationRun_required')
        if temperature is not None and (not math.isfinite(temperature) or temperature<=0):raise ValueError('positive_frozen_temperature_required')
        if threshold is not None and (not math.isfinite(threshold) or not 0<=threshold<=1):raise ValueError('frozen_threshold_in_unit_interval_required')
        plans=tuple(plans)
        self.plans={(p.dataset,p.video_id):p for p in plans}
        if len(self.plans)!=len(plans) or not plans:raise ValueError('unique_nonempty_manifest_videos_required')
        self.run=run;self.temperature=temperature;self.threshold=threshold
        self.clips={key:{} for key in self.plans};self.failures={}

    def add(self,clip):
        if not isinstance(clip,ClipLogit):raise TypeError('typed_clip_logit_required')
        if clip.run!=self.run:raise ValueError('mixed_model_checkpoint_seed_condition_or_provenance')
        key=(clip.dataset,clip.video_id)
        if key not in self.plans:raise ValueError('unexpected_dataset_or_video')
        plan=self.plans[key]
        if plan.analysis_status!='analyzed':raise ValueError('preprocessing_failure_cannot_receive_model_output')
        expected={a.index:a for a in plan.anchors}
        if clip.anchor!=expected.get(clip.anchor.index):raise ValueError('unlocked_clip_position_or_identity')
        if clip.anchor.index in self.clips[key]:raise ValueError('duplicate_clip_or_anchor')
        self.clips[key][clip.anchor.index]=clip
        if not isinstance(clip.logit,(int,float)) or not math.isfinite(clip.logit):self.failures[key]='nonfinite_logit'

    def mark_inference_failed(self,dataset,video_id,reason='inference_error'):
        key=(dataset,video_id)
        if key not in self.plans or self.plans[key].analysis_status!='analyzed' or reason not in INFERENCE_REASONS:
            raise ValueError('invalid_inference_failure')
        self.failures[key]=reason

    def finalize(self):
        records=[]
        for key,plan in sorted(self.plans.items()):
            if plan.analysis_status=='preprocessing_failed':status='preprocessing_failed';reason=plan.reason_code
            elif key in self.failures:status='inference_failed';reason=self.failures[key]
            elif set(self.clips[key])!=set(range(7)):status='inference_failed';reason='missing_required_clips'
            else:status='analyzed';reason=None
            if status!='analyzed':
                records.append(VideoPrediction(self.run,plan,status,reason,None,None,None,None,None,None,None));continue
            clips=tuple(self.clips[key][i] for i in range(7))
            # Deterministic index order; fsum stable under shuffled input submission.
            logit=math.fsum(c.logit/7 for c in clips)
            score=sigmoid(logit)
            calibrated=None if self.temperature is None else sigmoid(logit/self.temperature)
            chosen=score if calibrated is None else calibrated
            predicted=None if self.threshold is None else int(chosen>=self.threshold)
            records.append(VideoPrediction(self.run,plan,status,None,clips,logit,score,calibrated,self.temperature,self.threshold,predicted))
        return VideoPredictionBatch(records,_BATCH_SEAL)


def metric_inputs(batch):
    if not isinstance(batch,VideoPredictionBatch):raise TypeError('metrics_require_aggregated_video_batch_not_clip_rows')
    rows=[r for r in batch.records if r.status=='analyzed']
    return dict(video_keys=[(r.plan.dataset,r.plan.video_id) for r in rows],labels=[r.plan.label for r in rows],
                video_logits=[r.video_logit for r in rows],model_scores=[r.model_score for r in rows],
                calibrated_probabilities=[r.calibrated_probability for r in rows],source_groups=[r.plan.source_group for r in rows])


def confusion_inputs(batch):
    metrics=metric_inputs(batch)
    predictions=[r.predicted_class for r in batch.records if r.status=='analyzed']
    if any(p is None for p in predictions):raise ValueError('frozen_threshold_required_for_confusion_matrix')
    return metrics['labels'],predictions


def plans_from_frozen_rows(run,anchor_rows,outcome_rows,clip_rows):
    """Join frozen anchor/outcome/clip metadata; never sample alternative positions."""
    selected_outcomes=[r for r in outcome_rows if r['partition']==run.partition]
    outcomes={(r['dataset_condition'],r['file_id']):r for r in selected_outcomes}
    if len(outcomes)!=len(selected_outcomes):raise ValueError('duplicate_video_outcome')
    clips={}
    for row in clip_rows:
        if row['partition']!=run.partition:continue
        key=(row['dataset'],row['video_id'],row['start_index'])
        if key in clips:raise ValueError('ambiguous_clip_start')
        clips[key]=row
    grouped={}
    for row in anchor_rows:
        if row['partition']!=run.partition or row['contract_sha256']!=run.contract_sha256 or row['decision_sha256']!=run.anchor_decision_sha256:
            raise ValueError('anchor_provenance_mismatch')
        if row['k_eval']!=7:raise ValueError('frozen_K7_required')
        grouped.setdefault((row['dataset_condition'],row['video_id']),[]).append(row)
    if set(grouped)!=set(outcomes):raise ValueError('anchor_outcome_video_set_mismatch')
    plans=[]
    for key,rows in sorted(grouped.items()):
        outcome=outcomes[key]
        if outcome['contract_sha256']!=run.contract_sha256:raise ValueError('outcome_contract_mismatch')
        if rows[0]['analysis_status']=='preprocessing_failed':
            if len(rows)!=1 or rows[0]['prediction_row_allowed']:raise ValueError('invalid_failure_anchor_rows')
            anchors=();status='preprocessing_failed';reason=rows[0]['reason_code']
        else:
            anchors=[];status='analyzed';reason=None
            if outcome['analysis_status']!='analyzed':raise ValueError('anchor_outcome_status_mismatch')
            for row in rows:
                if row['analysis_status']!='analyzed' or not row['prediction_row_allowed'] or row['normalized_location']!=row['anchor_index']/6:
                    raise ValueError('invalid_success_anchor_row')
                clip=clips.get((*key,row['clip_start_index']))
                if clip is None or clip['contract_sha256']!=run.contract_sha256 or clip['cache_key']!=row['cache_key']:
                    raise ValueError('locked_anchor_clip_missing_or_mismatched')
                anchors.append(Anchor(row['anchor_index'],row['clip_start_index'],clip['clip_id']))
        plans.append(VideoPlan(*key,outcome['label'],outcome['source_group'],status,reason,tuple(anchors)))
    return tuple(plans)


def load_frozen_plans(run,anchor_path,outcome_path,clip_path):
    """Read only frozen metadata; bind the exact anchor file before joining rows."""
    import pyarrow.parquet as pq
    from swinfusionpp.models.checkpoints import file_sha256
    if file_sha256(anchor_path)!=run.anchor_manifest_sha256:raise ValueError('anchor_manifest_sha256_mismatch')
    anchors=pq.read_table(anchor_path).to_pylist()
    outcomes=pq.read_table(outcome_path,columns=['dataset_condition','file_id','partition','label','source_group','contract_sha256','analysis_status']).to_pylist()
    clips=pq.read_table(clip_path,columns=['dataset','video_id','partition','start_index','clip_id','contract_sha256','cache_key']).to_pylist()
    return plans_from_frozen_rows(run,anchors,outcomes,clips)
