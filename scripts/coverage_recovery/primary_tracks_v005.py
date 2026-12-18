"""Candidate dominant-face selection invariant to camera zoom between segments."""
from statistics import median
from scripts.coverage_recovery.primary_tracks import area, select_continuous_primary_track


def select_by_relative_area(tracking,areas):
    records=[]
    for segment in tracking['segments']:
        ratios=[]
        for index in segment['selected_indices']:
            selected=tracking['decisions'][index]['selected_candidate_id']
            current=areas[index]
            ratios.append(current[selected]/max(current.values()))
        records.append(dict(segment,median_relative_face_area=median(ratios)))
    best=max(records,key=lambda r:(r['median_relative_face_area'],len(r['valid_clip_starts']),
                                   len(r['selected_indices']),-r['selected_indices'][0])) if records else None
    return dict(tracking,segments=records,selected=best,
        policy='Largest eligible initialization; unchanged identity/spatial gates. Rank continuous segments by median face area relative to the largest detected face in each frame, then valid clips, frame count, and earlier start. Never stitch segments.')


def select_continuous_relative_primary_track(timestamps,candidates,*,initialization_confidence_min=.98):
    tracking=select_continuous_primary_track(timestamps,candidates,initialization_confidence_min=initialization_confidence_min)
    areas=[{f.candidate_id:area(f) for f in faces} for faces in candidates]
    return select_by_relative_area(tracking,areas)
