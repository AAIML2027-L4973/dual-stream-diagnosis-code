"""Per-phase audit records for model implementation; never bypass prerequisite gates."""
import json
import re
import sys

import yaml

from scripts.phase_common import ROOT, atomic_write_json, atomic_write_text, atomic_write_yaml, combined_digest, sha256_file, utc_now


def begin(phase,dependencies,inputs):
    statepath=ROOT/'state/phase_state.yaml';state=yaml.safe_load(statepath.read_text())
    rows={r['phase_id']:r for r in state['phases']};row=rows[phase]
    if row['status']=='PASSED':raise RuntimeError('immutable_accepted_phase')
    for number in dependencies:
        dep=rows[number]
        if dep['status']!='PASSED' or sha256_file(ROOT/dep['completion_record'])!=dep['completion_record_sha256']:
            raise RuntimeError(f'unsatisfied_dependency_{number}')
    row.setdefault('previous_attempts',[]).append({k:v for k,v in row.items() if k!='previous_attempts'})
    row.update(status='RUNNING',attempt=row['attempt']+1,started_at=utc_now(),completed_at=None,next_phase_authorized=False)
    run=ROOT/f'logs/execution/phase{phase}_model_{row["started_at"].replace(":", "").replace("-", "")}'
    run.mkdir(parents=True,exist_ok=False)
    context=dict(phase=phase,dependencies=dependencies,inputs={str(p.relative_to(ROOT)):sha256_file(p) for p in inputs},
                 started_at=row['started_at'],attempt=row['attempt'],run=str(run.relative_to(ROOT)))
    atomic_write_json(run/'intent.json',context)
    atomic_write_yaml(statepath,state)
    return run,context


def fail(context,error):
    run=ROOT/context['run'];atomic_write_json(run/'failure.json',dict(error=type(error).__name__,message=str(error),at=utc_now()))
    statepath=ROOT/'state/phase_state.yaml';state=yaml.safe_load(statepath.read_text())
    row=next(r for r in state['phases'] if r['phase_id']==context['phase'])
    row.update(status='FAILED',next_phase_authorized=False);atomic_write_yaml(statepath,state)


def close(context,*,goal,commands,decisions,criteria,outputs,measurements,risks,handoff):
    if not criteria or any(c['status']!='PASS' or not c['evidence'] for c in criteria):
        raise RuntimeError('acceptance_criteria_incomplete')
    for path,digest in context['inputs'].items():
        if sha256_file(ROOT/path)!=digest:raise RuntimeError(f'input_changed_during_phase:{path}')
    run=ROOT/context['run'];phase=context['phase']
    statepath=ROOT/'state/phase_state.yaml';state=yaml.safe_load(statepath.read_text())
    row=next(r for r in state['phases'] if r['phase_id']==phase)
    if row['status']!='RUNNING' or row['attempt']!=context['attempt']:raise RuntimeError('phase_attempt_changed')
    hashes={str(p.relative_to(ROOT)):sha256_file(p) for p in outputs}
    completed=utc_now()
    report=dict(context,completed_at=completed,criteria=criteria,artifacts=hashes,measurements=measurements,passed=True)
    reportpath=run/'acceptance.json';atomic_write_json(reportpath,report)
    # A re-opened phase (new attempt) gets the next record version; earlier
    # records stay immutable. The RUNNING/attempt check above prevents double closes.
    version=1
    while (ROOT/f'docs/phase_completion/phase_{phase:03d}_completion_v{version:03d}.txt').exists():version+=1
    record=ROOT/f'docs/phase_completion/phase_{phase:03d}_completion_v{version:03d}.txt'
    sections=[
        ('PHASE IDENTITY',f'Phase {phase}: {row["title"]}\nMilestone {row["milestone_id"]}; attempt {row["attempt"]}; PASSED\nStarted {context["started_at"]}; completed {completed}'),
        ('GOAL AND OUTCOME',goal),
        ('EXACT INPUTS',json.dumps(context['inputs'],indent=2)+'\nDependency completion records verified: '+str(context['dependencies'])),
        ('CHRONOLOGICAL WORK','Dependency and input hashes checked, start intent recorded, implementation and configuration verified by actual tests, measurements captured, acceptance reviewed, record written and hash-linked before advancing.'),
        ('COMMANDS AND CHANGES','\n'.join(commands)),
        ('DECISIONS AND APPROVALS',decisions),
        ('OUTPUTS AND HASHES',json.dumps(hashes,indent=2)),
        ('ACCEPTANCE CRITERIA',json.dumps(criteria,indent=2)),
        ('TESTS AND MEASUREMENTS',json.dumps(measurements,indent=2)),
        ('FAILURES AND RISKS',risks),
        ('REPRODUCIBILITY','Project root '+str(ROOT)+'; execution Python '+sys.executable+'. Re-run the test commands above without changing accepted artifacts. Report '+str(reportpath.relative_to(ROOT))+' SHA256 '+sha256_file(reportpath)),
        ('FUTURE SESSION HANDOFF',handoff)]
    body='\n\n'.join(f'{i}. {name}\n{text}' for i,(name,text) in enumerate(sections,1))+'\n'
    if len(re.findall(r'^\d+\. [A-Z ]+$',body,re.M))!=12:raise RuntimeError('missing_required_sections')
    # Record only whitelisted file evidence, not environments or credential objects.
    if re.search(r'(?i)(applicationKey|api_key|authorization)\s*[:=]\s*[^\s]+',body):
        raise RuntimeError('possible_secret_in_completion_record')
    atomic_write_text(record,body)
    row.update(status='PASSED',completed_at=completed,inputs_hash=combined_digest([ROOT/p for p in context['inputs']]),
               outputs_hash=combined_digest(outputs),acceptance_report=str(reportpath.relative_to(ROOT)),
               completion_record=str(record.relative_to(ROOT)),completion_record_sha256=sha256_file(record),next_phase_authorized=phase!=50)
    atomic_write_yaml(statepath,state)
    print(json.dumps(dict(phase=phase,status='PASSED',record=row['completion_record'],sha256=row['completion_record_sha256']),indent=2))
