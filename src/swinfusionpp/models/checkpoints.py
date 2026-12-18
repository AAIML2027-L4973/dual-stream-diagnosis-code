"""Explicit approved checkpoint specifications, integrity checks and RGB normalization."""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import torch
import torchvision
from torchvision.models import swin_b
from torchvision.models.video import swin3d_b
import yaml


ROOT=Path(__file__).resolve().parents[3]
MEAN=(0.485,0.456,0.406)
STD=(0.229,0.224,0.225)


@dataclass(frozen=True)
class CheckpointSpec:
    phase: int
    decision: str
    enum: str
    filename: str
    sha256_prefix: str
    parameters: int
    classes: int
    pretraining: str

    @property
    def url(self):
        return 'https://download.pytorch.org/models/'+self.filename


SPECS={
    'swin_b':CheckpointSpec(24,'D-02','Swin_B_Weights.IMAGENET1K_V1','swin_b-68c6b09e.pth',
                            '68c6b09e',87768224,1000,'ImageNet-1K'),
    'video_swin_b':CheckpointSpec(25,'D-03','Swin3D_B_Weights.KINETICS400_V1','swin3d_b_1k-24f7c7c6.pth',
                                  '24f7c7c6',88048984,400,'ImageNet-1K initialization; Kinetics-400 training'),
}


def file_sha256(path):
    checksum=hashlib.sha256()
    with Path(path).open('rb') as source:
        for block in iter(lambda:source.read(8*1024*1024),b''):checksum.update(block)
    return checksum.hexdigest()


def normalize_rgb(crops):
    """Normalize existing NCHW/BTCHW uint8 crops without changing geometry."""
    if not isinstance(crops,torch.Tensor) or crops.dtype!=torch.uint8:
        raise TypeError('neutral_RGB_uint8_required')
    if crops.ndim not in (4,5) or tuple(crops.shape[-3:])!=(3,224,224):
        raise ValueError('aligned_RGB_224_NCHW_or_BTCHW_required')
    if crops.ndim==5 and crops.shape[1]!=16:
        raise ValueError('exactly_16_frames_required')
    shape=(1,)*(crops.ndim-3)+(3,1,1)
    data=crops.to(dtype=torch.float32)/255.0
    mean=data.new_tensor(MEAN).reshape(shape)
    std=data.new_tensor(STD).reshape(shape)
    return (data-mean)/std


def checkpoint_paths(kind, root=ROOT):
    if kind not in SPECS:raise ValueError('unsupported_backbone')
    return root/'artifacts/pretrained'/kind,root/'configs/models'/f'{kind}_backbone.yaml'


def verify_checkpoint(kind, root=ROOT):
    spec=SPECS[kind]
    directory,config_path=checkpoint_paths(kind,root)
    config=yaml.safe_load(config_path.read_text())
    manifest=json.loads((directory/'checkpoint_manifest.json').read_text())
    for item in (config,manifest):
        if item.get('architecture')!=kind or item.get('weight_enum')!=spec.enum or item.get('url')!=spec.url:
            raise ValueError('checkpoint_identity_mismatch')
    if manifest.get('filename')!=spec.filename:
        raise ValueError('checkpoint_filename_mismatch')
    expected=config['checkpoint_sha256']
    if len(expected)!=64 or not expected.startswith(spec.sha256_prefix) or manifest.get('sha256')!=expected:
        raise ValueError('checkpoint_digest_registration_mismatch')
    path=directory/spec.filename
    if path.stat().st_size!=manifest['bytes'] or file_sha256(path)!=expected:
        raise ValueError('checkpoint_bytes_or_sha256_mismatch')
    if config.get('mean')!=list(MEAN) or config.get('std')!=list(STD) or config.get('clip_length')!=16:
        raise ValueError('normalization_or_clip_contract_mismatch')
    return path,manifest


def load_pretrained(kind, root=ROOT):
    """Load only the registered official state dictionary; never auto-download."""
    path,manifest=verify_checkpoint(kind,root)
    validate_runtime()
    state=torch.load(path,map_location='cpu',weights_only=True)
    if not isinstance(state,dict) or not all(isinstance(k,str) and isinstance(v,torch.Tensor) for k,v in state.items()):
        raise ValueError('plain_tensor_state_dict_required')
    constructor=swin_b if kind=='swin_b' else swin3d_b
    model=constructor(weights=None)
    result=model.load_state_dict(state,strict=True)
    if result.missing_keys or result.unexpected_keys:
        raise ValueError('checkpoint_key_mismatch')
    if sum(p.numel() for p in model.parameters())!=SPECS[kind].parameters:
        raise ValueError('base_parameter_count_mismatch')
    if any(not torch.isfinite(t).all() for t in state.values() if t.is_floating_point()):
        raise ValueError('nonfinite_checkpoint_tensor')
    return model


def validate_runtime():
    """Explicit historical/Blackwell pairs; model sources remain hash-pinned."""
    pair=(str(torch.__version__),str(torchvision.__version__))
    if pair not in {('2.2.2+cu121','0.17.2+cu121'),('2.7.1+cu128','0.22.1+cu128')}:
        raise RuntimeError('unregistered_torch_torchvision_runtime:'+repr(pair))
    # The two upstream Swin implementation files are byte-identical in these
    # versions. Require their accepted hashes even for standalone model loading.
    import inspect
    for kind,constructor in [('swin_b',swin_b),('video_swin_b',swin3d_b)]:
        directory,_=checkpoint_paths(kind)
        manifest=json.loads((directory/'checkpoint_manifest.json').read_text())
        source=inspect.getsourcefile(inspect.unwrap(constructor))
        if file_sha256(source)!=manifest['provenance']['torchvision_0_17_2_model_source.py']['sha256']:
            raise RuntimeError('upstream_model_source_changed')
