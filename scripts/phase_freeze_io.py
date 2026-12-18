"""Retry-safe immutable phase artifacts; never silently rewrite accepted inputs."""
import json
import yaml

from scripts.phase_common import ROOT,atomic_write_json,atomic_write_yaml,sha256_file
from scripts.model_phase_record import begin


def immutable_json(path,value):
    if path.exists():
        if json.loads(path.read_text())!=value:raise ValueError('immutable_json_changed:'+str(path))
    else:atomic_write_json(path,value)


def immutable_yaml(path,value):
    if path.exists():
        if yaml.safe_load(path.read_text())!=value:raise ValueError('immutable_yaml_changed:'+str(path))
    else:atomic_write_yaml(path,value)


def phase_context(phase,dependencies,inputs):
    path=ROOT/f'logs/execution/phase{phase}_freeze_context.json'
    if path.exists():
        context=json.loads(path.read_text());state=yaml.safe_load((ROOT/'state/phase_state.yaml').read_text())
        row=next(r for r in state['phases'] if r['phase_id']==phase)
        if row['status']!='RUNNING' or row['attempt']!=context['attempt']:raise ValueError('phase_attempt_not_resumable')
        for name,digest in context['inputs'].items():
            if sha256_file(ROOT/name)!=digest:raise ValueError('phase_input_changed:'+name)
        return context
    _,context=begin(phase,dependencies,inputs);atomic_write_json(path,context);return context
