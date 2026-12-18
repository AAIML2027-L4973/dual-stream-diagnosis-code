"""Pure all-split clip consistency checks; does not authorize pixel access."""
from swinfusionpp.data.evaluation_anchors import anchor_starts

def inspect_records(row,audit,clips,recipe):
    for key in ('file_id','dataset_condition','partition','experiment_role','source_sha256'):
        if audit[key]!=row[key]:raise ValueError('audit_manifest_mismatch:'+key)
    if row['partition'] not in ('train','validation','test') or row['dataset_condition'] not in ('ffpp_deepfakes_hq','ffpp_deepfakes_lq','celeb_df_v2','deeperforensics_1_0'):
        raise ValueError('declared_measurement_partition_required')
    if recipe['file_id']!=row['file_id'] or recipe['source_sha256']!=row['source_sha256'] or recipe['source_relative_path']!=row['relative_path']:
        raise ValueError('recipe_source_mismatch')
    if recipe['policy_sha256']!=audit['policy_sha256']:raise ValueError('recipe_policy_mismatch')
    indices=audit['selected_frame_indices'];native=audit['native_frame_indices']
    timestamps=audit['selected_source_timestamps'];requested=audit['requested_timestamps']
    if not indices or indices!=sorted(set(indices)) or native!=sorted(set(native)):
        raise ValueError('invalid_frame_order')
    if any(len(x)!=len(indices) for x in (native,timestamps,audit['frame_pixel_sha256'],recipe['frames'])):
        raise ValueError('frame_metadata_length_mismatch')
    if any(i<0 or i>=len(requested) for i in indices):raise ValueError('frame_index_out_of_range')
    if any(a>=b for values in (timestamps,requested) for a,b in zip(values,values[1:])):
        raise ValueError('nonmonotonic_timestamps')
    for position,frame in enumerate(recipe['frames']):
        if (frame['native_index'],frame['timestamp_seconds'],frame['pixel_sha256'])!=(native[position],timestamps[position],audit['frame_pixel_sha256'][position]):
            raise ValueError('recipe_frame_binding_mismatch')
    available=set(indices);starts=[]
    for start in range(max(0,len(requested)-15)):
        present=[i for i in range(start,start+16) if i in available]
        gap=longest=0
        for i in range(start,start+16):
            gap=0 if i in available else gap+1;longest=max(longest,gap)
        if len(present)>=14 and longest<=2:starts.append(start)
    if len(starts)<7 or audit['valid_clip_starts']!=starts or [c['start_index'] for c in clips]!=starts:
        raise ValueError('clip_starts_mismatch')
    if audit['anchor_starts']!=list(anchor_starts(starts,7)):raise ValueError('anchor_mismatch')
    mapping={index:p for p,index in enumerate(indices)}
    metadata=dict(dataset=row['dataset_condition'],partition=row['partition'],class_label=row['label_name'],
                  source_group=row['source_group'],identity_group=row['identity_group'] or '',
                  video_id=row['file_id'],derivative_id=row['derivative_group'],evidence_status='valid')
    for clip in clips:
        if any(clip[k]!=v for k,v in metadata.items()):raise ValueError('clip_manifest_mismatch')
        if len(clip['frames'])!=16:raise ValueError('clip_frame_count_mismatch')
        start=clip['start_index'];present=[i for i in range(start,start+16) if i in available]
        if clip['original_valid_frame_count']!=len(present):raise ValueError('original_valid_count_mismatch')
        for offset,reference in enumerate(clip['frames']):
            index=start+offset;source=min(present,key=lambda i:(abs(i-index),i))
            expected=dict(position=offset,requested_timestamp_seconds=requested[index],source_timestamp_seconds=timestamps[mapping[source]],
                          source_frame_key=f"{audit['cache_key']}:{mapping[source]}",is_filled_repeat=index not in available,
                          fill_distance_positions=abs(source-index))
            if reference!=expected:raise ValueError('clip_frame_reference_mismatch')
