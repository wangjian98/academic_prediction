"""实验模块"""

from .new_method import (
    experiment_full_data,
    experiment_low_resource,
    experiment_feature_ablation,
    experiment_uncertainty,
    main as run_new_method_experiment
)

__all__ = [
    'experiment_full_data',
    'experiment_low_resource', 
    'experiment_feature_ablation',
    'experiment_uncertainty',
    'run_new_method_experiment'
]