"""Official checksum-bound SCRFD on hard training cases; no classifier changes."""
import importlib.util
import json
import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image,ImageDraw
from scripts.phase_common import ROOT,atomic_write_json,sha256_file,utc_now
from scripts.coverage_recovery.decoder import ExactTimestampDecoder
from scripts.coverage_detector_probe import views
from swinfusionpp.data.decoder import probe_video


class ResearchSCRFD:
    def __init__(self):
        directory=ROOT/'artifacts/pretrained/coverage_scrfd'
        provenance=json.loads((directory/'provenance.json').read_text())
        for name in ('det_10g.onnx','upstream_scrfd.py'):
            if sha256_file(directory/name)!=provenance['files'][name]:raise ValueError('SCRFD_provenance_mismatch')
        specification=importlib.util.spec_from_file_location('coverage_upstream_scrfd',directory/'upstream_scrfd.py')
        module=importlib.util.module_from_spec(specification);specification.loader.exec_module(module)
        options=ort.SessionOptions();options.intra_op_num_threads=2;options.inter_op_num_threads=1
        options.log_severity_level=3
        session=ort.InferenceSession(str(directory/'det_10g.onnx'),sess_options=options,providers=['CPUExecutionProvider'])
        self.detector=module.SCRFD(model_file=str(directory/'det_10g.onnx'),session=session)

    def detect(self,rgb):
        return self.detector.detect(cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR),thresh=.6,input_size=(640,640))


def main():
    cv2.setNumThreads(1);detector=ResearchSCRFD()
    previous=ROOT/'artifacts/pilots/coverage_detector_views_v001/report.json'
    cases=json.loads(previous.read_text())['rows'];decoder=ExactTimestampDecoder()
    directory=ROOT/'artifacts/pilots/coverage_scrfd_views_v001';directory.mkdir(parents=True,exist_ok=True)
    output=directory/'report.json'
    if output.exists():raise FileExistsError('preserve_existing_diagnostic')
    reports=[]
    for case in cases:
        if case['partition']!='train':raise ValueError('training_only_probe')
        source=ROOT/case['source'];meta=probe_video(source)
        if meta.input_sha256!=case['source_sha256']:raise ValueError('source_hash_mismatch')
        frames=decoder.decode_many(source,[meta.duration_seconds*f for f in (.15,.5,.85)])
        sheet=Image.new('RGB',(1280,720),'white');draw=ImageDraw.Draw(sheet);attempts=[]
        for i,frame in enumerate(frames):
            if frame.status!='ok':raise RuntimeError('diagnostic_frame_not_decodable')
            rgb=frame.rgb
            if meta.rotation_degrees:rgb=np.ascontiguousarray(np.rot90(rgb,k=-(meta.rotation_degrees//90)))
            for j,(name,view) in enumerate(views(rgb)):
                boxes,landmarks=detector.detect(view)
                record=dict(view=name,timestamp=frame.requested_timestamp_seconds,boxes=boxes.tolist(),
                            landmarks=None if landmarks is None else landmarks.tolist())
                attempts.append(record)
                picture=Image.fromarray(rgb);overlay=ImageDraw.Draw(picture)
                for box in boxes:overlay.rectangle(tuple(box[:4]),outline='lime',width=3)
                picture.thumbnail((320,210));sheet.paste(picture,(320*j,240*i))
                draw.text((320*j+3,240*i+212),f'{name}: n={len(boxes)} max={max(boxes[:,4],default=0):.3f}',fill='black')
        imagepath=directory/(case['file_id']+'.jpg');sheet.save(imagepath,quality=95)
        result=dict(file_id=case['file_id'],partition='train',source=case['source'],attempts=attempts,
                    contact_sheet=str(imagepath.relative_to(ROOT)),classifier_pixels_modified=False,
                    accepted_by_view={v:sum(len(a['boxes']) for a in attempts if a['view']==v) for v in ('original','gaussian7','gaussian7_clahe','gaussian7_gamma_half')})
        reports.append(result);print(json.dumps(dict(file_id=result['file_id'],accepted_by_view=result['accepted_by_view'])),flush=True)
    atomic_write_json(output,dict(at=utc_now(),prototype_only=True,training_only=True,
        threshold=.6,threshold_not_equivalent_to_MTCNN_confidence=True,onnxruntime=ort.__version__,
        model_provenance_sha256=sha256_file(ROOT/'artifacts/pretrained/coverage_scrfd/provenance.json'),
        rows=reports,full_coverage_achieved=False,quality_review_required=True,
        deployment_license='non-commercial research only; commercial permission not established'))


if __name__=='__main__':main()
