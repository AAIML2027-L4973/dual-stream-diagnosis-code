"""Candidate segmented tracking: never join different tracks into one clip."""
from collections import defaultdict
from swinfusionpp.data.identity_tracking import IdentityTracker
from swinfusionpp.data.clips import FrameSlot,valid_clip_starts


def select_continuous_track(timestamps,candidates,*,initialization_confidence_min=.98):
    if len(timestamps)!=len(candidates):raise ValueError('timestamp_candidate_length_mismatch')
    def fresh():return IdentityTracker(embedding_distance_max=.35,spatial_distance_max=.50,
        initialization_confidence_min=initialization_confidence_min,ambiguity_cost_delta=.05,maximum_consecutive_gaps=2)
    tracker=fresh();segment=0;decisions=[];segments=defaultdict(list)
    for index,(timestamp,faces) in enumerate(zip(timestamps,candidates)):
        decision=tracker.update(timestamp,faces)
        if decision.status=='terminated':
            tracker=fresh();segment+=1
            decision=tracker.update(timestamp,faces)
        row=dict(index=index,segment_id=segment,**decision.to_dict())
        decisions.append(row)
        if decision.status in ('initialized','associated'):segments[segment].append(index)
    records=[]
    for identifier,indices in segments.items():
        selected=set(indices)
        slots=[FrameSlot(t,object() if i in selected else None) for i,t in enumerate(timestamps)]
        starts=valid_clip_starts(slots,stride=1,minimum_valid_frames=14,maximum_consecutive_gaps=2)
        records.append(dict(segment_id=identifier,selected_indices=indices,valid_clip_starts=list(starts)))
    best=max(records,key=lambda r:(len(r['valid_clip_starts']),len(r['selected_indices']),-r['selected_indices'][0])) if records else None
    return dict(decisions=decisions,segments=records,selected=best,
        policy='Choose one continuous segment by valid clip count, valid frame count, then earlier start; never stitch identities or segments.')
