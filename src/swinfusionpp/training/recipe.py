"""Numerically explicit fixed recipe and stage-based optimization policy."""
import math
from torch import nn

FIXED=dict(optimizer='AdamW',betas=[.9,.999],eps=1e-8,loss='BCEWithLogitsLoss',
    precision='bfloat16',gradient_clip_norm=1.,effective_batch=16,new_lr=1e-4,backbone_lr=1e-5,
    weight_decay=.05,warmup_fraction=.1,scheduler='linear_warmup_cosine',max_epochs=30,
    patience=6,min_delta=.001,min_stop_epoch=8,unfreeze_stage4_epoch=4,unfreeze_stage3_epoch=8,
    seed_slots=[260901,260902,260903],selection=['roc_auc','pr_auc','negative_bce','negative_epoch'],
    weight_decay_exclusions=['bias','LayerNorm','scalar_gates'],sampler='class_group_video_clip',
    epoch_size='ceil(analyzed_training_videos/effective_batch)*effective_batch',augmentation='configs/data/randaugment_v001.yaml')


def validate_fixed(config):
    if config.get('optimization_regimen')!='fixed_no_bo':raise ValueError('fixed_regimen_required')
    if any(k in config for k in ('trial','trial_number','study','study_id','search_space')):raise ValueError('hpo_fields_forbidden')
    for key,value in FIXED.items():
        if config.get(key)!=value:raise ValueError('fixed_recipe_mismatch:'+key)
    if config.get('partition_access')!=['train','validation']:raise ValueError('source_train_validation_only')


def optimizer_groups(model,config):
    groups={};norm_ids={id(p) for m in model.modules() if isinstance(m,nn.LayerNorm) for p in m.parameters(recurse=False)}
    for name,p in model.named_parameters():
        backbone=name.startswith(('backbone.','spatial.','video.')) and not name.startswith('backbone.head.')
        decay=id(p) not in norm_ids and 'bias' not in name.rsplit('.',1)[-1] and p.ndim!=0
        groups.setdefault((backbone,decay),[]).append(p)
    return [dict(params=ps,lr=config['backbone_lr'] if b else config['new_lr'],
                 weight_decay=config['weight_decay'] if d else 0.,name=('backbone' if b else 'new')+('_decay' if d else '_no_decay'))
            for (b,d),ps in groups.items()]


def set_training_stage(model,epoch,config):
    """Frozen backbone blocks stay in eval; trained blocks include merge/norm."""
    model.train()
    s4=epoch>=config['unfreeze_stage4_epoch'];s3=epoch>=config['unfreeze_stage3_epoch']
    if hasattr(model,'set_trainable_groups'):
        model.set_trainable_groups(['head']+(['stage4'] if s4 else [])+(['stage3'] if s3 else []))
        return
    for backbone,stage4,stage3 in [(model.spatial,6,4),(model.video,5,3)]:
        backbone.eval()
        for p in backbone.parameters():p.requires_grad_(False)
        if s4:
            for module in backbone.features[stage3 if s3 else stage4:]:
                module.train()
                for p in module.parameters():p.requires_grad_(True)


def learning_rate_multiplier(step,total_steps,warmup_fraction=.1):
    warmup=max(1,math.ceil(total_steps*warmup_fraction))
    if step<warmup:return (step+1)/warmup
    return .5*(1+math.cos(math.pi*min(1.,(step-warmup)/max(1,total_steps-warmup))))


def rank(metrics,epoch_or_trial):
    return (metrics['roc_auc'],metrics['pr_auc'],-metrics['bce'],-epoch_or_trial)
