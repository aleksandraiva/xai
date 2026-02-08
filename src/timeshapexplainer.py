from scipy import stats
import timeshap
import numpy as np
from typing import List
import timeshap
from timeshap.utils import calc_avg_event, calc_avg_sequence, get_avg_score_with_avg_event
from timeshap.explainer import local_report

class TimeSHAPExplainer:
    
    def __init__(self, model, X_padded: np.ndarray, feature_cols: List[str], numerical_cols: List[str] =[], categorical_cols: List[str] = [], class_names: List[str] = []):
        self.model = model
        self.X_padded = X_padded
        self.feature_cols = feature_cols        
        self.numerical_cols = numerical_cols
        self.categorical_cols = categorical_cols
        self.class_names = class_names
        
        # Create feature indexes
        self.numerical_idxs = [i for i, col in enumerate(feature_cols) if col in numerical_cols] if numerical_cols else list(range(len(feature_cols)))
        self.categorical_idxs = [i for i, col in enumerate(feature_cols) if col in categorical_cols]
        
        
    def get_avg_event(self):
        avg_num = np.median(self.X_padded.reshape(-1, self.X_padded.shape[2])[:, self.numerical_idxs], axis=0) 
        cat_mode = stats.mode(self.X_padded.reshape(-1, self.X_padded.shape[2])[:, self.categorical_idxs], axis=0)[0].reshape(-1) 
        avg_event = np.concatenate([avg_num, cat_mode]).reshape(1, -1)
        return avg_event
    
    def get_avg_sequence(self, avg_event):
        avg_sequence = timeshap.utils.calc_avg_sequence(
            data=self.X_padded, 
            numerical_feats=self.numerical_idxs, 
            categorical_feats=self.categorical_idxs, 
            model_features=list(range(len(self.feature_cols)))
        )
        return avg_sequence
    
    def get_local_report(self, wrapper, instance, pruning_dict, event_dict, feature_dict, cell_dict, baseline):
        return timeshap.explainer.local_report(wrapper, instance, pruning_dict, event_dict, feature_dict, cell_dict, baseline)

    def get_local_explanations(self, wrapper, instance, pruning_dict, event_dict, feature_dict, cell_dict,baseline):
        return timeshap.explainer.calc_local_report(f=wrapper,
                            data=instance,
                            pruning_dict=pruning_dict,
                            event_dict=event_dict,
                            feature_dict=feature_dict,
                            cell_dict=cell_dict,
                            baseline=baseline,
                            model_features=None,
                            entity_col=None,
                            entity_uuid=None,
                            time_col=None,
                            verbose=False,
                            )

    def get_global_report(self, wrapper, data, pruning_dict, event_dict, feature_dict, baseline, time_col=None, entity_col=None):
        return timeshap.explainer.global_report(f=wrapper, data=data, pruning_dict=pruning_dict, event_dict=event_dict, feature_dict=feature_dict, baseline=baseline,  time_col=time_col, entity_col=entity_col)
    
    def get_global_explanations(self, wrapper, data, pruning_dict, event_dict, feature_dict, baseline, feature_cols):
        return timeshap.explainer.calc_global_explanations(
                             f=wrapper,
                             data=data,
                             pruning_dict=pruning_dict,
                             event_dict=event_dict,
                             feature_dict=feature_dict,
                             baseline = baseline,
                             model_features = None,
                             schema = feature_cols,
                             entity_col = None,
                             time_col = None,
                             append_to_files = False,
                             max_instances = 10000,
                             verbose = False,
                             )
    
    def get_pruning_plot():
        pass 
    def get_event_plot():
        pass
    def get_feature_plot():
        pass
    def get_cell_plot():
        pass

