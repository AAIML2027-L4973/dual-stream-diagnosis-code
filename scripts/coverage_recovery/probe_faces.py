"""Training-only face/track recovery candidate; does not amend the active cache."""
import argparse
from collections import Counter,defaultdict
import importlib.metadata
import json
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image,ImageDraw
import pyarrow.parquet as pq
import torch

from scripts.phase_common import ROOT,atomic_write_json,sha256_file,utc_now
from scripts.coverage_recovery.decoder import ExactTimestampDecoder
from scripts.coverage_recovery.tracks import select_continuous_track
from swinfusionpp.data.alignment import align_face,AlignmentError
from swinfusionpp.data.decoder import probe_video,requested_timestamps
from swinfusionpp.data.face_detection import UniversalMTCNNDetector
from swinfusionpp.data.identity_tracking import FaceCandidate,FaceNetEmbedder


class StoredProposals:
    def __init__(self,candidates):self.candidates=candidates
    def detect(self,image,*,landmarks=True):
        if not self.candidates:return None,None,None
        return (np.asarray([c['box_xyxy'] for c in self.candidates]),
                np.asarray([c['score'] for c in self.candidates]),
                np.asarray([c['landmarks_xy'] for c in self.candidates]))


def schedule(metadata,target_rate=2.,minimum_samples=32):
    values=requested_timestamps(metadata.duration_seconds,target_rate)
    if len(values)>=minimum_samples:return values
    rate=metadata.average_rate_fps
    if not rate or rate<=0:return values
    last=max(0.,metadata.duration_seconds-1./rate)
    count=min(minimum_samples,max(1,int(round(metadata.duration_seconds*rate))))
    return np.linspace(0,last,count).tolist()


class Probe:
    def __init__(self,device='cpu',target_rate=2.,minimum_samples=32):
        torch.set_num_threads(2);cv2.setNumThreads(1);torch.manual_seed(20260920)
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark=False
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        self.device=device;self.decoder=ExactTimestampDecoder()
        self.target_rate=target_rate;self.minimum_samples=minimum_samples
        self.detector=UniversalMTCNNDetector(confidence_threshold=.98,minimum_box_side_px=20,device=device)
        self.embedder=FaceNetEmbedder(ROOT/'artifacts/pretrained/torch/checkpoints/20180402-114759-vggface2.pt',device=device)

    def run(self,row,directory,*,export_inputs=False):
        from scripts.coverage_cache import require_allowed_partition
        require_allowed_partition(row)
        start=time.monotonic();source=ROOT/row['relative_path'];metadata=probe_video(source)
        if metadata.input_sha256!=row['source_sha256']:raise ValueError('source_hash_mismatch')
        if metadata.status!='ok':raise RuntimeError('metadata_not_decodable')
        key=row['cache_key'];oldroot=ROOT/f'artifacts/preprocessing/cache_v002/{key[:2]}/{key}'
        oldpath=oldroot/'audit.json';old=json.loads(oldpath.read_text());marker=json.loads((oldroot/'complete.json').read_text())
        if sha256_file(oldpath)!=marker['files']['audit.json']:raise ValueError('legacy_proposals_checksum_mismatch')
        old_by_index={d['returned_frame_index']:p for d,p in zip(old['decoded'],old['detections']) if d['status']=='ok' and p is not None}
        timestamps=schedule(metadata,self.target_rate,self.minimum_samples);frames=self.decoder.decode_many(source,timestamps)
        crops=[];layout=[];detection=[];alignment_errors=[];reused=0
        for i,frame in enumerate(frames):
            if frame.status!='ok':detection.append(None);continue
            rgb=frame.rgb
            if metadata.rotation_degrees:rgb=np.ascontiguousarray(np.rot90(rgb,k=-(metadata.rotation_degrees//90)))
            previous=old_by_index.get(frame.returned_frame_index)
            reuse=previous is not None and all(len(c['landmarks_xy'])==5 for c in previous['candidates'])
            if reuse:
                detector=UniversalMTCNNDetector(confidence_threshold=.98,minimum_box_side_px=20,
                    backend=StoredProposals(previous['candidates']))
                attempt=detector.detect(rgb,frame_id=str(i));reused+=1
            else:attempt=self.detector.detect(rgb,frame_id=str(i))
            if attempt.status=='detector_error':raise RuntimeError('detector_backend_error:'+str(attempt.error))
            detection.append(dict(attempt.to_dict(),proposal_source='verified_legacy_native_frame' if reuse else 'fresh_detection'))
            for candidate in attempt.candidates:
                if not candidate.accepted:continue
                try:crop,_=align_face(rgb,candidate.landmarks_xy,crop_margin_fraction=.35)
                except AlignmentError as error:
                    alignment_errors.append(dict(frame=i,candidate=candidate.candidate_index,error=str(error)));continue
                layout.append((i,candidate));crops.append(crop)
            frame.rgb=None
        batches=[self.embedder.embed(crops[i:i+16]) for i in range(0,len(crops),16)]
        embeddings=np.concatenate(batches) if batches else np.empty((0,512),np.float32)
        candidates=[[] for _ in frames];crop_by_id={}
        for (index,candidate),embedding,crop in zip(layout,embeddings,crops):
            identifier=f'f{index:04d}c{candidate.candidate_index}'
            candidates[index].append(FaceCandidate(identifier,candidate.box_xyxy,candidate.score,tuple(map(float,embedding))))
            crop_by_id[identifier]=crop
        tracking=select_continuous_track(timestamps,candidates);selected=tracking['selected']
        indices=selected['selected_indices'] if selected else []
        starts=selected['valid_clip_starts'] if selected else []
        report=dict(file_id=row['file_id'],condition=row['dataset_condition'],partition=row['partition'],
            source_path=row['relative_path'],source_sha256=row['source_sha256'],legacy_reason=row['reason_code'],
            legacy_valid_clips=row['valid_clip_count'],legacy_audit_sha256=sha256_file(oldpath),
            candidate_valid_clips=len(starts),candidate_valid_frames=len(indices),
            seven_clips_available=len(starts)>=7,training_clips_available=len(starts)>=2,
            requested_frames=len(frames),decode_counts=dict(Counter(f.status for f in frames)),
            reused_proposal_frames=reused,new_proposal_frames=sum(f.status=='ok' for f in frames)-reused,
            accepted_faces=len(crops),alignment_errors=alignment_errors,
            decoded=[f.audit_dict() for f in frames],detections=detection,tracking=tracking,
            seconds=time.monotonic()-start,device=self.device,
            sampling_policy=dict(target_rate_fps=self.target_rate,minimum_requested_samples=self.minimum_samples),quality_review_passed=False,
            final_preprocessing_acceptance=False)
        out=directory/row['file_id'];out.mkdir(parents=True,exist_ok=True)
        if indices:
            sampled=[indices[i] for i in np.linspace(0,len(indices)-1,min(8,len(indices))).round().astype(int)]
            sheet=Image.new('RGB',(224*4,250*2),'white');draw=ImageDraw.Draw(sheet)
            for position,index in enumerate(sampled):
                identifier=tracking['decisions'][index]['selected_candidate_id']
                sheet.paste(Image.fromarray(crop_by_id[identifier]),((position%4)*224,(position//4)*250))
                draw.text(((position%4)*224+4,(position//4)*250+225),f'frame {index}; {timestamps[index]:.3f}s',fill='black')
            imagepath=out/'selected_track_contact_sheet.jpg';sheet.save(imagepath,quality=95)
            report['contact_sheet']=str(imagepath.relative_to(ROOT));report['contact_sheet_sha256']=sha256_file(imagepath)
        atomic_write_json(out/'report.json',report)
        if export_inputs:
            pixels=[crop_by_id[tracking['decisions'][i]['selected_candidate_id']] for i in indices]
            return dict(report=report,frames=np.stack(pixels) if pixels else np.empty((0,224,224,3),np.uint8),
                selected_frame_indices=indices,decoded=[f.audit_dict() for f in frames])
        return {k:report[k] for k in ('file_id','condition','legacy_reason','legacy_valid_clips','candidate_valid_clips',
            'candidate_valid_frames','seven_clips_available','training_clips_available','seconds','quality_review_passed')}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--condition',default='ffpp_deepfakes_hq')
    parser.add_argument('--per-stratum',type=int,default=1);parser.add_argument('--device',default='cpu')
    parser.add_argument('--output',required=True);args=parser.parse_args()
    directory=ROOT/args.output
    if not directory.resolve().is_relative_to((ROOT/'artifacts/pilots').resolve()):raise ValueError('pilot_output_required')
    directory.mkdir(parents=True,exist_ok=True)
    rows=pq.read_table(ROOT/'artifacts/preprocessing/indexes_v002/analysis_outcomes_v002.parquet',
        filters=[('partition','=','train'),('experiment_role','=','primary'),('dataset_condition','=',args.condition)]).to_pylist()
    if not rows:raise ValueError('unknown_development_condition')
    groups=defaultdict(list)
    for row in rows:groups[row['reason_code'] or 'analyzed'].append(row)
    chosen=[row for _,items in sorted(groups.items()) for row in sorted(items,key=lambda r:r['file_id'])[:args.per_stratum]]
    probe=Probe(args.device);results=[]
    for row in chosen:
        existing=directory/row['file_id']/'report.json'
        if existing.exists():raise FileExistsError('preserve_existing_probe_evidence')
        result=probe.run(row,directory);results.append(result);print(json.dumps(result),flush=True)
    report=dict(at=utc_now(),prototype_only=True,test_or_validation_access=False,rows=results,
        all_seven_clip_candidates=all(r['seven_clips_available'] for r in results),
        quality_review_required=True,
        versions={n:importlib.metadata.version(n) for n in ('torch','torchvision','facenet-pytorch','av','numpy','opencv-python-headless')},
        candidate_code_sha256={str(p.relative_to(ROOT)):sha256_file(p) for p in sorted((ROOT/'scripts/coverage_recovery').glob('*.py'))})
    atomic_write_json(directory/'summary.json',report)


if __name__=='__main__':main()
