"""Training-only diagnostic: detection views never replace classifier pixels."""
import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image,ImageDraw
import pyarrow.parquet as pq
import torch
from scripts.phase_common import ROOT,atomic_write_json,sha256_file,utc_now
from scripts.coverage_recovery.decoder import ExactTimestampDecoder
from swinfusionpp.data.decoder import probe_video
from swinfusionpp.data.face_detection import UniversalMTCNNDetector


def views(rgb):
    blurred=cv2.GaussianBlur(rgb,(7,7),0)
    lab=cv2.cvtColor(blurred,cv2.COLOR_RGB2LAB)
    lab[:,:,0]=cv2.createCLAHE(clipLimit=2.,tileGridSize=(8,8)).apply(lab[:,:,0])
    enhanced=cv2.cvtColor(lab,cv2.COLOR_LAB2RGB)
    gamma=np.round(np.sqrt(blurred.astype(np.float32)/255.)*255.).clip(0,255).astype(np.uint8)
    return [('original',rgb),('gaussian7',blurred),('gaussian7_clahe',enhanced),('gaussian7_gamma_half',gamma)]


def main():
    torch.set_num_threads(2);cv2.setNumThreads(1)
    directory=ROOT/'artifacts/pilots/coverage_detector_views_v001';directory.mkdir(parents=True,exist_ok=True)
    output=directory/'report.json'
    if output.exists():raise FileExistsError('preserve_previous_probe')
    rows=pq.read_table(ROOT/'artifacts/preprocessing/indexes_v002/analysis_outcomes_v002.parquet',
        filters=[('partition','=','train'),('dataset_condition','=','deeperforensics_1_0')]).to_pylist()
    ids=json.loads((ROOT/'artifacts/pilots/coverage_development_sweep_v001/summary.json').read_text())['remaining_candidate_failures']
    chosen={r['file_id'] for r in ids if r['condition']=='deeperforensics_1_0' and r['candidate_valid_frames']==0}
    rows=sorted([r for r in rows if r['file_id'] in chosen],key=lambda r:r['file_id'])
    detector=UniversalMTCNNDetector(confidence_threshold=.98,minimum_box_side_px=20,device='cpu')
    records=[]
    for row in rows:
        source=ROOT/row['relative_path'];metadata=probe_video(source)
        if metadata.input_sha256!=row['source_sha256']:raise ValueError('source_hash_mismatch')
        frames=ExactTimestampDecoder().decode_many(source,[metadata.duration_seconds*f for f in (.15,.5,.85)])
        sheet=Image.new('RGB',(4*320,3*240),'white');draw=ImageDraw.Draw(sheet);results=[]
        for i,frame in enumerate(frames):
            if frame.status!='ok':raise RuntimeError('probe_frame_not_decodable')
            rgb=frame.rgb
            if metadata.rotation_degrees:rgb=np.ascontiguousarray(np.rot90(rgb,k=-(metadata.rotation_degrees//90)))
            for j,(name,view) in enumerate(views(rgb)):
                detected=detector.detect(view,frame_id=str(i))
                if detected.status=='detector_error':raise RuntimeError(detected.error)
                record=dict(timestamp=frame.requested_timestamp_seconds,view=name,**detected.to_dict());results.append(record)
                # Draw detector boxes on ORIGINAL pixels for inspection.
                picture=Image.fromarray(rgb);overlay=ImageDraw.Draw(picture)
                for c in detected.candidates:
                    if c.accepted:overlay.rectangle(c.box_xyxy,outline='lime',width=3)
                picture.thumbnail((320,210));sheet.paste(picture,(320*j,240*i))
                scores=[c.score for c in detected.candidates]
                draw.text((320*j+3,240*i+212),f'{name}: n={sum(c.accepted for c in detected.candidates)} max={max(scores,default=0):.3f}',fill='black')
        imagepath=directory/(row['file_id']+'.jpg');sheet.save(imagepath,quality=95)
        result=dict(file_id=row['file_id'],partition='train',source=row['relative_path'],source_sha256=row['source_sha256'],
                    attempts=results,contact_sheet=str(imagepath.relative_to(ROOT)),contact_sheet_sha256=sha256_file(imagepath),
                    classifier_pixels_modified=False,coverage_acceptance=False)
        records.append(result)
        print(json.dumps(dict(file_id=row['file_id'],accepted_by_view={v:sum(len([c for c in a['candidates'] if c['accepted']]) for a in results if a['view']==v) for v in ('original','gaussian7','gaussian7_clahe','gaussian7_gamma_half')})),flush=True)
    atomic_write_json(output,dict(at=utc_now(),training_only=True,prototype_only=True,rows=records,
        code_sha256=sha256_file(Path(__file__)),classifier_pixels_modified=False))


if __name__=='__main__':main()
