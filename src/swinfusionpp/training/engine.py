"""Source-only, epoch-resumable fixed/HPO training with strict video objectives."""
import gc
import json
import math
from pathlib import Path
import random
import shutil
import time

import numpy as np
import psutil
from sklearn.metrics import roc_auc_score,average_precision_score
import torch
from torch.utils.data import DataLoader,Sampler
import yaml

from scripts.phase_common import ROOT,atomic_write_json,atomic_write_parquet,sha256_file,utc_now
from swinfusionpp.models.checkpoints import normalize_rgb
from swinfusionpp.models.full_model import SwinFusionModel
from swinfusionpp.models.standalone_swin import StandaloneSwinB
from swinfusionpp.models.standalone_video_swin import StandaloneVideoSwinB
from swinfusionpp.models.gated_updates import named_gates
from swinfusionpp.evaluation.video_aggregation import VideoAggregator,ClipLogit,metric_inputs
from .source_data import SourceClips,HierarchicalSampler,derive_seed,worker_init
from .recipe import validate_fixed,optimizer_groups,set_training_stage,learning_rate_multiplier,rank
from .checkpoint_resume import save_checkpoint,load_checkpoint,state_digest
from .durability import upload_verified,retain_checkpoint_files


class EpochDraws(Sampler):
    def __init__(self):self.draws=[];self.completed_epochs=0
    def __iter__(self):return iter(self.draws)
    def __len__(self):return len(self.draws)
    def state_dict(self):return dict(completed_epochs=self.completed_epochs)
    def load_state_dict(self,state):self.completed_epochs=state['completed_epochs']


def build_model(name):
    if name=='spatial':return StandaloneSwinB()
    if name=='video':return StandaloneVideoSwinB()
    if name not in ('full','topology','capacity'):raise ValueError('unregistered_model')
    return SwinFusionModel(name)


def video_metrics(labels,logits):
    labels=np.asarray(labels,dtype=np.int64);logits=np.asarray(logits,dtype=np.float64)
    if set(labels.tolist())!={0,1} or not np.isfinite(logits).all():raise ValueError('finite_two_class_video_objective_required')
    return dict(roc_auc=float(roc_auc_score(labels,logits)),
        pr_auc=float(average_precision_score(labels,logits)),
        bce=float(np.mean(np.logaddexp(0,logits)-labels*logits)),
        pr_auc_definition='average_precision',analyzed_videos=len(labels))


def early_stop_due(history,config):
    if not history or history[-1]['epoch']<config['min_stop_epoch']:return False
    high=-float('inf');bad=0
    for item in history:
        if item['metrics']['roc_auc']>=high+config['min_delta']:high=item['metrics']['roc_auc'];bad=0
        else:bad+=1
    return bad>=config['patience']


def validate_config(config):
    if config.get('partition_access')!=['train','validation']:raise ValueError('source_train_validation_only')
    if config['optimization_regimen']=='fixed_no_bo':validate_fixed(config)
    elif config['optimization_regimen']=='dataset_specific_bo':
        from .hpo import validate_hpo
        validate_hpo(config)
    else:raise ValueError('unknown_optimization_regimen')
    if config['effective_batch'] not in (8,16):raise ValueError('effective_batch_outside_protocol')
    if config['model'] not in ('spatial','video','full','topology','capacity'):raise ValueError('unknown_model')
    if config['purpose'] not in ('hpo_pilot','hpo','principal'):raise ValueError('explicit_training_purpose_required')


def validate_epoch(model,dataset,loader,config,checkpoint):
    run,plans,indices=dataset.validation_plans(config['model'],sha256_file(checkpoint),config['seed'])
    aggregator=VideoAggregator(run,plans);anchor_by_clip={a.clip_id:(p,a) for p in plans for a in p.anchors}
    model.eval();start=time.monotonic()
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
        for batch in loader:
            x=normalize_rgb(batch['rgb'].cuda(non_blocking=True));logits=model(x).float().cpu().flatten().tolist()
            for clip_id,logit in zip(batch['clip_id'],logits):
                plan,anchor=anchor_by_clip[clip_id]
                aggregator.add(ClipLogit(run,plan.dataset,plan.video_id,anchor,float(logit)))
    predictions=aggregator.finalize();inputs=metric_inputs(predictions)
    metrics=video_metrics(inputs['labels'],inputs['video_logits'])
    metrics.update(manifest_videos=len(plans),preprocessing_failed=sum(p.analysis_status=='preprocessing_failed' for p in plans),
                   validation_seconds=time.monotonic()-start)
    expected=sum(p.analysis_status=='analyzed' for p in plans)
    if metrics['analyzed_videos']!=expected:raise RuntimeError('incomplete_validation_inference')
    return metrics,predictions.to_rows()


def run_training(config,*,callback=None,datasets=None):
    validate_config(config)
    # v020 recipe runs receive their acceptance-gated datasets from the driver
    # (the shared-memory pool location is runtime state, not run config).
    if (config.get('data_protocol')=='recipe_v020')!=(datasets is not None):raise ValueError('data_protocol_dataset_mismatch')
    run_id=config['run_id'];directory=ROOT/config['output_dir'];directory.mkdir(parents=True,exist_ok=True)
    checkpointdir=ROOT/config['checkpoint_dir'];checkpointdir.mkdir(parents=True,exist_ok=True)
    configpath=directory/'config.json'
    if configpath.exists() and json.loads(configpath.read_text())!=config:raise RuntimeError('immutable_run_config_changed')
    if not configpath.exists():atomic_write_json(configpath,config)
    if (directory/'result.json').exists():return json.loads((directory/'result.json').read_text())
    if shutil.disk_usage(ROOT).free<50*1024**3:raise RuntimeError('disk_safety_floor')
    policy=yaml.safe_load((ROOT/'configs/training/resource_policy.yaml').read_text())
    torch.set_num_threads(policy['cpu_threads']);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    seed=config['seed'];torch.manual_seed(seed);random.seed(seed);np.random.seed(seed)
    if datasets is None:
        train=SourceClips(config['condition'],'train',augmentation=True)
        validation=SourceClips(config['condition'],'validation',augmentation=False)
    else:train,validation=datasets
    microbatch=min(policy['models'][config['model']]['microbatch'],config['effective_batch'])
    if config['effective_batch']%microbatch:raise ValueError('microbatch_must_divide_effective_batch')
    sampler=HierarchicalSampler(train.clips,seed);draws=EpochDraws()
    sample_count=len(sampler.epoch(1,config['effective_batch'])[0]);steps_per_epoch=sample_count//config['effective_batch']
    _,_,validation_indices=validation.validation_plans(config['model'],'0'*64,seed)
    loaderargs=dict(num_workers=policy['loader_workers'],pin_memory=True,persistent_workers=True,
        prefetch_factor=policy['prefetch_factor'],worker_init_fn=worker_init,multiprocessing_context='spawn')
    trainloader=DataLoader(train,batch_size=microbatch,sampler=draws,
        generator=torch.Generator().manual_seed(derive_seed(seed,'train_loader')),**loaderargs)
    validationloader=DataLoader(validation,batch_size=microbatch,sampler=validation_indices,
        generator=torch.Generator().manual_seed(derive_seed(seed,'val_loader')),**loaderargs)
    model=build_model(config['model']).cuda()
    optimizer=torch.optim.AdamW(optimizer_groups(model,config),betas=tuple(config['betas']),eps=config['eps'],fused=True)
    scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lambda step:learning_rate_multiplier(step,steps_per_epoch*config['max_epochs'],config['warmup_fraction']))
    scaler=torch.amp.GradScaler('cuda',enabled=False)
    sourcepaths=[]
    for folder in ('src/swinfusionpp/models','src/swinfusionpp/training','src/swinfusionpp/evaluation','src/swinfusionpp/data'):
        sourcepaths.extend(sorted((ROOT/folder).glob('*.py')))
    bindings=dict(run_id=run_id,config_sha256=sha256_file(configpath),train=train.binding,validation=validation.binding,
        source_sha256={str(p.relative_to(ROOT)):sha256_file(p) for p in sourcepaths},
        environment_sha256=sha256_file(ROOT/'configs/environment/requirements-rtx5090.freeze.txt'),
        pretrained_sha256=[model_config_sha for model_config_sha in (
            yaml.safe_load((ROOT/'configs/models/swin_b_backbone.yaml').read_text())['checkpoint_sha256'],
            yaml.safe_load((ROOT/'configs/models/video_swin_b_backbone.yaml').read_text())['checkpoint_sha256'])])
    bindingpath=directory/'bindings.json'
    if bindingpath.exists() and json.loads(bindingpath.read_text())!=bindings:raise RuntimeError('run_code_or_data_binding_changed')
    atomic_write_json(bindingpath,bindings)
    proofs_path=directory/'remote_proofs.json';proofs=json.loads(proofs_path.read_text()) if proofs_path.exists() else {}
    checkpoints=sorted(checkpointdir.glob('epoch_*.pt'))
    if checkpoints:
        load_checkpoint(checkpoints[-1],model,optimizer,scheduler,scaler,draws,bindings)
        payload=torch.load(checkpoints[-1],map_location='cpu',weights_only=True)
        comparisons={name:state_digest(payload[name])==state_digest(value) for name,value in
            dict(model=model.state_dict(),optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),sampler=draws.state_dict()).items()}
        if not all(comparisons.values()):raise RuntimeError('restored_trial_state_mismatch')
        atomic_write_json(directory/f'resume_epoch_{draws.completed_epochs:03d}.json',dict(passed=True,comparisons=comparisons,
            checkpoint=str(checkpoints[-1].relative_to(ROOT)),sha256=sha256_file(checkpoints[-1]),at=utc_now()))
        del payload
        print(json.dumps(dict(run_id=run_id,resumed_epoch=draws.completed_epochs,checkpoint=str(checkpoints[-1]))),flush=True)
    history=[json.loads(p.read_text()) for p in sorted(directory.glob('epoch_*.json'))]
    if history and history[-1]['epoch']>draws.completed_epochs:raise RuntimeError('metrics_ahead_of_durable_checkpoint')
    state='COMPLETED';started=time.monotonic();remote_seconds=0.;deleted=[]
    # If checkpoint committed before an interrupted validation, finish that
    # validation first; no optimizer update is silently replayed or skipped.
    sealpath=directory/'sealed_epochs.json';sealed=json.loads(sealpath.read_text()) if sealpath.exists() else []
    first_epoch=draws.completed_epochs if draws.completed_epochs and draws.completed_epochs not in sealed else draws.completed_epochs+1
    if history and history[-1]['epoch'] in sealed and early_stop_due(history,config):first_epoch=config['max_epochs']+1
    for epoch in range(first_epoch,config['max_epochs']+1):
        checkpoint=checkpointdir/f'epoch_{epoch:03d}.pt'
        if epoch>draws.completed_epochs:
            set_training_stage(model,epoch,config)
            draws.draws,sampling=sampler.epoch(epoch,config['effective_batch'])
            samplepath=directory/f'sampling_{epoch:03d}.json';atomic_write_json(samplepath,sampling)
            optimizer.zero_grad(set_to_none=True);torch.cuda.reset_peak_memory_stats();start=time.monotonic();losses=[];steps=[]
            accumulated=0;data_seconds=0.;tick=time.monotonic()
            for batch_number,batch in enumerate(trainloader):
                data_seconds+=time.monotonic()-tick
                x=normalize_rgb(batch['rgb'].cuda(non_blocking=True));y=batch['label'].cuda(non_blocking=True)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    logits=model(x);loss=torch.nn.functional.binary_cross_entropy_with_logits(logits.float(),y)
                if not torch.isfinite(loss):raise RuntimeError('nonfinite_training_loss')
                (loss*len(x)/config['effective_batch']).backward();losses.append(float(loss.detach()));accumulated+=len(x)
                if accumulated==config['effective_batch']:
                    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),config['gradient_clip_norm'],error_if_nonfinite=True)
                    optimizer.step();scheduler.step();optimizer.zero_grad(set_to_none=True);accumulated=0
                    steps.append(dict(step=len(steps),gradient_norm=float(norm),lrs=[g['lr'] for g in optimizer.param_groups],
                        sampler_seed=sampling['seed'],sample_positions=[len(steps)*config['effective_batch'],(len(steps)+1)*config['effective_batch']]))
                tick=time.monotonic()
            if accumulated or len(steps)!=steps_per_epoch:raise RuntimeError('optimizer_step_accounting_mismatch')
            torch.cuda.synchronize();draws.completed_epochs=epoch
            training=dict(epoch=epoch,training_bce=float(np.mean(losses)),training_seconds=time.monotonic()-start,
                loader_wait_seconds=data_seconds,optimizer_steps=len(steps),samples=len(draws.draws),
                peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(),
                host_rss_bytes=psutil.Process().memory_info().rss,gates={n:float(p.detach()) for n,p in named_gates(model)},steps=steps)
            atomic_write_json(directory/f'training_{epoch:03d}.json',training)
            partial=checkpoint.with_suffix(checkpoint.suffix+'.partial')
            if partial.exists():partial.rename(partial.with_name(partial.name+'.interrupted_'+str(time.time_ns())))
            save_checkpoint(checkpoint,model,optimizer,scheduler,scaler,draws,bindings)
        else:training=json.loads((directory/f'training_{epoch:03d}.json').read_text())
        summarypath=directory/f'epoch_{epoch:03d}.json'
        predictionpath=directory/f'validation_{epoch:03d}.parquet'
        if summarypath.exists():
            summary=json.loads(summarypath.read_text());metrics=summary['metrics']
            if sha256_file(checkpoint)!=summary['checkpoint_sha256'] or sha256_file(predictionpath)!=summary['predictions_sha256']:
                raise RuntimeError('committed_epoch_artifact_changed')
        else:
            metrics,predictions=validate_epoch(model,validation,validationloader,config,checkpoint)
            import pyarrow as pa
            atomic_write_parquet(predictionpath,pa.Table.from_pylist(predictions))
            summary=dict(epoch=epoch,metrics=metrics,checkpoint=str(checkpoint.relative_to(ROOT)),
                checkpoint_sha256=sha256_file(checkpoint),predictions=str(predictionpath.relative_to(ROOT)),predictions_sha256=sha256_file(predictionpath),training=training)
            atomic_write_json(summarypath,summary)
        history=[h for h in history if h['epoch']!=epoch]+[summary]
        best=max(history,key=lambda h:rank(h['metrics'],h['epoch']))
        backup_start=time.monotonic()
        for p in (configpath,bindingpath,checkpoint,checkpoint.with_suffix('.pt.json'),predictionpath,directory/f'epoch_{epoch:03d}.json',directory/f'training_{epoch:03d}.json',directory/f'sampling_{epoch:03d}.json'):
            proof=upload_verified(p,run_id,restore=p==checkpoint and epoch==1)
            if p==checkpoint:
                proofs[p.name]=proof
                atomic_write_json(proofs_path,proofs)
        atomic_write_json(proofs_path,proofs)
        deleted.extend(retain_checkpoint_files(checkpointdir,[checkpoint,ROOT/best['checkpoint']],proofs,directory/'local_retention.jsonl'))
        if epoch not in sealed:sealed.append(epoch)
        atomic_write_json(sealpath,sealed)
        remote_seconds+=time.monotonic()-backup_start
        atomic_write_json(directory/'progress.json',dict(run_id=run_id,state='RUNNING',completed_epoch=epoch,max_epochs=config['max_epochs'],
            best_epoch=best['epoch'],best_metrics=best['metrics'],remote_seconds=remote_seconds,at=utc_now()))
        print(json.dumps(dict(run_id=run_id,epoch=epoch,training_bce=training['training_bce'],metrics=metrics,best_epoch=best['epoch'])),flush=True)
        if callback and callback(epoch,metrics,summary):state='PRUNED';break
        if early_stop_due(history,config):break
        if shutil.disk_usage(ROOT).free<50*1024**3:raise RuntimeError('disk_safety_floor')
    best=max(history,key=lambda h:rank(h['metrics'],h['epoch']))
    result=dict(run_id=run_id,state=state,purpose=config['purpose'],optimization_regimen=config['optimization_regimen'],
        completed_epochs=draws.completed_epochs,best=best,elapsed_seconds=time.monotonic()-started,
        remote_seconds=remote_seconds,history=history,bindings=bindings,
        local_checkpoints_released=len(deleted),released_checkpoints_recoverable_from_remote=True,
        test_or_target_access=False,at=utc_now())
    atomic_write_json(directory/'result.json',result)
    upload_verified(directory/'result.json',run_id);upload_verified(proofs_path,run_id)
    del trainloader,validationloader,model,optimizer,scheduler,scaler,train,validation
    gc.collect();torch.cuda.empty_cache()
    return result
