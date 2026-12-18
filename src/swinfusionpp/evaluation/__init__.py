"""Public evaluation entry points consume complete video prediction batches only."""
from .video_aggregation import EvaluationRun, Anchor, VideoPlan, ClipLogit, VideoAggregator, metric_inputs, confusion_inputs

__all__=['EvaluationRun','Anchor','VideoPlan','ClipLogit','VideoAggregator','metric_inputs','confusion_inputs']
