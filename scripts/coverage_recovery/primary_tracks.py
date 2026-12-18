"""Training-developed candidate: prioritize the dominant face, never clip count."""
from collections import defaultdict
from dataclasses import replace
import math
from statistics import median
from swinfusionpp.data.identity_tracking import IdentityTracker
from swinfusionpp.data.clips import FrameSlot, valid_clip_starts


def area(face):
    x1,y1,x2,y2 = face.box_xyxy
    if not all(math.isfinite(v) for v in face.box_xyxy) or x2<=x1 or y2<=y1:
        raise ValueError('invalid_candidate_geometry')
    return (x2-x1)*(y2-y1)


def select_continuous_primary_track(timestamps,candidates,*,initialization_confidence_min=.98):
    if len(timestamps)!=len(candidates):
        raise ValueError('timestamp_candidate_length_mismatch')
    def fresh():
        return IdentityTracker(embedding_distance_max=.35,spatial_distance_max=.50,
            initialization_confidence_min=initialization_confidence_min,
            ambiguity_cost_delta=.05,maximum_consecutive_gaps=2)
    def update(tracker,timestamp,faces):
        eligible=[f for f in faces if f.score>=initialization_confidence_min]
        if tracker.previous is None and eligible:
            selected=min(eligible,key=lambda f:(-area(f),-f.score,f.candidate_id))
            decision=tracker.update(timestamp,[selected])
            return replace(decision,ambiguity=len(eligible)>1)
        return tracker.update(timestamp,faces)
    tracker=fresh();segment=0;decisions=[];segments=defaultdict(list);areas=defaultdict(list)
    for index,(timestamp,faces) in enumerate(zip(timestamps,candidates)):
        if len({f.candidate_id for f in faces})!=len(faces):
            raise ValueError('duplicate_candidate_id')
        for face in faces:area(face)
        decision=update(tracker,timestamp,faces)
        if decision.status=='terminated':
            tracker=fresh();segment+=1
            decision=update(tracker,timestamp,faces)
        decisions.append(dict(index=index,segment_id=segment,**decision.to_dict()))
        if decision.status in ('initialized','associated'):
            face=next(f for f in faces if f.candidate_id==decision.selected_candidate_id)
            segments[segment].append(index);areas[segment].append(area(face))
    records=[]
    for identifier,indices in segments.items():
        selected=set(indices)
        slots=[FrameSlot(t,object() if i in selected else None) for i,t in enumerate(timestamps)]
        starts=valid_clip_starts(slots,stride=1,minimum_valid_frames=14,maximum_consecutive_gaps=2)
        records.append(dict(segment_id=identifier,selected_indices=indices,valid_clip_starts=list(starts),
                            median_face_area_pixels=median(areas[identifier])))
    # Do not accept a small background track just because it offers more clips.
    best=max(records,key=lambda r:(r['median_face_area_pixels'],len(r['valid_clip_starts']),
                                   len(r['selected_indices']),-r['selected_indices'][0])) if records else None
    return dict(decisions=decisions,segments=records,selected=best,
        policy='Largest eligible initialization; unchanged identity/spatial association; select one segment by median face area before clip count. No stitching or fallback to a smaller segment for coverage.')
