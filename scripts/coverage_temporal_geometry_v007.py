"""Versioned geometry-logging extension of historical temporal localization.

Only a bounded 17-native-frame neighborhood is averaged for detector/tracker
metadata. No averaged or enhanced pixels are supplied as classifier evidence.
"""
from collections import deque,Counter
import hashlib
import json
import time
import av
import cv2
import numpy as np
from PIL import Image,ImageDraw
import torch
from scripts.phase_common import ROOT,atomic_write_json,sha256_file
from scripts.coverage_recovery.decoder import ExactTimestampDecoder
from scripts.coverage_recovery.probe_faces import schedule
from scripts.coverage_recovery.primary_tracks_v005 import select_continuous_relative_primary_track as select_continuous_track
from scripts.coverage_scrfd_probe import ResearchSCRFD
from scripts.coverage_detector_probe import views
from swinfusionpp.data.alignment import align_face,AlignmentError
from swinfusionpp.data.decoder import probe_video
from swinfusionpp.data.identity_tracking import FaceCandidate,FaceNetEmbedder


def context_means(source,indices,radius=8):
    wanted=set(indices);output={};queue=deque(maxlen=2*radius+1)
    def emit(center):
        selected=[(i,rgb,pts) for i,rgb,pts in queue if abs(i-center)<=radius]
        if not selected:return
        output[center]=dict(rgb=np.stack([r[1] for r in selected]).mean(axis=0,dtype=np.float32).round().clip(0,255).astype(np.uint8),
                            native_indices=[r[0] for r in selected],pts=[r[2] for r in selected])
    with av.open(str(source)) as container:
        stream=next(s for s in container.streams if s.type=='video');stream.codec_context.thread_count=2
        for index,frame in enumerate(container.decode(stream)):
            if frame.pts is None or frame.time_base is None:continue
            rgb=frame.to_ndarray(format='rgb24');height,width=rgb.shape[:2]
            scale=min(1.,640./max(height,width));size=(max(1,round(width*scale)),max(1,round(height*scale)))
            small=cv2.resize(rgb,size,interpolation=cv2.INTER_AREA) if scale<1 else rgb
            queue.append((index,small,float(frame.pts*frame.time_base)))
            center=index-radius
            if center in wanted:emit(center)
    for center in sorted(wanted-set(output)):emit(center)
    if set(output)!=wanted:raise ValueError('native_context_missing_requested_center')
    return output


class TemporalProbe:
    def __init__(self):
        torch.set_num_threads(2);cv2.setNumThreads(1);torch.manual_seed(20260920)
        torch.use_deterministic_algorithms(True)
        self.decoder=ExactTimestampDecoder();self.detector=ResearchSCRFD()
        self.embedder=FaceNetEmbedder(ROOT/'artifacts/pretrained/torch/checkpoints/20180402-114759-vggface2.pt',device='cpu')

    def run(self,row,directory,*,export_inputs=False):
        from scripts.coverage_cache import require_allowed_partition
        require_allowed_partition(row)
        start=time.monotonic();source=ROOT/row['relative_path'];meta=probe_video(source)
        if meta.input_sha256!=row['source_sha256']:raise ValueError('source_hash_mismatch')
        timestamps=schedule(meta,target_rate=4.,minimum_samples=64)
        decoded=self.decoder.decode_many(source,timestamps)
        contexts=context_means(source,[f.returned_frame_index for f in decoded if f.status=='ok'])
        raw_crops=[];tracking_crops=[];layout=[];attempts=[]
        for index,frame in enumerate(decoded):
            if frame.status!='ok':continue
            original=frame.rgb;context=contexts[frame.returned_frame_index];mean=context['rgb']
            if meta.rotation_degrees:
                original=np.ascontiguousarray(np.rot90(original,k=-(meta.rotation_degrees//90)))
                mean=np.ascontiguousarray(np.rot90(mean,k=-(meta.rotation_degrees//90)))
            chosen=None;view_attempts=[]
            # A fixed fallback order, never chosen by model-classification scores.
            available=views(mean)
            for name,view in (available[0],available[3],available[2],available[1]):
                boxes,landmarks=self.detector.detect(view)
                eligible=[]
                if landmarks is not None:
                    for j,box in enumerate(boxes):
                        xy=landmarks[j]
                        if np.isfinite(box).all() and np.isfinite(xy).all() and xy.shape==(5,2) and min(box[2]-box[0],box[3]-box[1])>=10:
                            eligible.append(j)
                view_attempts.append(dict(view=name,boxes=boxes.tolist(),eligible_indices=eligible))
                if eligible:chosen=(name,view,boxes,landmarks,eligible);break
            attempts.append(dict(frame=index,native_frame=frame.returned_frame_index,context_indices=context['native_indices'],
                context_pts=context['pts'],views=view_attempts))
            if chosen is not None:
                name,view,boxes,landmarks,eligible=chosen
                scale=np.array([original.shape[1]/view.shape[1],original.shape[0]/view.shape[0]])
                for j in eligible:
                    box=boxes[j];points=landmarks[j]
                    try:
                        evidence_crop,_=align_face(original,points*scale,crop_margin_fraction=.35)
                        metadata_crop,_=align_face(view,points,crop_margin_fraction=.35)
                    except AlignmentError:continue
                    identifier=f'f{index:04d}c{j}'
                    raw_crops.append(evidence_crop);tracking_crops.append(metadata_crop)
                    layout.append(dict(frame=index,candidate_id=identifier,score=float(box[4]),
                        box_xyxy=(box[:4]*np.tile(scale,2)).tolist(),view=name,
                        original_landmarks_xy=(points*scale).tolist(),
                        classifier_crop_sha256=hashlib.sha256(evidence_crop.tobytes()).hexdigest(),
                        tracking_view_crop_sha256=hashlib.sha256(metadata_crop.tobytes()).hexdigest()))
            frame.rgb=None
        batches=[self.embedder.embed(tracking_crops[i:i+16]) for i in range(0,len(tracking_crops),16)]
        embeddings=np.concatenate(batches) if batches else np.empty((0,512),np.float32)
        candidates=[[] for _ in decoded];raw_by_id={};meta_by_id={}
        for info,embedding,raw,aux in zip(layout,embeddings,raw_crops,tracking_crops):
            candidates[info['frame']].append(FaceCandidate(info['candidate_id'],tuple(info['box_xyxy']),info['score'],tuple(map(float,embedding))))
            raw_by_id[info['candidate_id']]=raw;meta_by_id[info['candidate_id']]=aux
        tracking=select_continuous_track(timestamps,candidates,initialization_confidence_min=.6)
        selected=tracking['selected'];indices=selected['selected_indices'] if selected else []
        starts=selected['valid_clip_starts'] if selected else []
        output=directory/row['file_id'];output.mkdir(parents=True,exist_ok=True)
        report=dict(file_id=row['file_id'],condition=row['dataset_condition'],partition=row['partition'],source_path=row['relative_path'],
            source_sha256=row['source_sha256'],legacy_reason=row['reason_code'],candidate_valid_frames=len(indices),candidate_valid_clips=len(starts),
            seven_clips_available=len(starts)>=7,training_clips_available=len(starts)>=2,
            accepted_faces=len(layout),decode_counts=dict(Counter(f.status for f in decoded)),
            detector_attempts=attempts,layout=layout,tracking=tracking,seconds=time.monotonic()-start,
            decoded=[f.audit_dict() for f in decoded], rotation_degrees=meta.rotation_degrees,
            geometry_schema_version=1, historical_pooled_prototype_reused=True,
            classifier_pixels_source='unfiltered_original_target_native_frame; only geometric face alignment',
            context_used_for='detector_and_tracking_metadata_only',context_radius_native_frames=8,
            quality_review_passed=False,full_coverage_achieved=False)
        if indices:
            positions=[indices[i] for i in np.linspace(0,len(indices)-1,min(8,len(indices))).round().astype(int)]
            for name,crops in [('original_classifier_crops',raw_by_id),('auxiliary_tracking_crops',meta_by_id)]:
                sheet=Image.new('RGB',(896,500),'white');draw=ImageDraw.Draw(sheet)
                for j,index in enumerate(positions):
                    identifier=tracking['decisions'][index]['selected_candidate_id']
                    sheet.paste(Image.fromarray(crops[identifier]),((j%4)*224,(j//4)*250))
                    draw.text(((j%4)*224+3,(j//4)*250+225),f'frame {index}: {timestamps[index]:.3f}s',fill='black')
                imagepath=output/(name+'.jpg');sheet.save(imagepath,quality=95)
                report[name]=str(imagepath.relative_to(ROOT))
        atomic_write_json(output/'report.json',report)
        if export_inputs:
            pixels=[raw_by_id[tracking['decisions'][i]['selected_candidate_id']] for i in indices]
            return dict(report=report,frames=np.stack(pixels) if pixels else np.empty((0,224,224,3),np.uint8),
                selected_frame_indices=indices,decoded=[f.audit_dict() for f in decoded])
        return {k:report[k] for k in ('file_id','condition','candidate_valid_frames','candidate_valid_clips','seven_clips_available','seconds')}
