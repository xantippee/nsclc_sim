import pandas as pd
import numpy as np
from lifelines import CoxPHFitter
from sklearn.model_selection import train_test_split
from lifelines.utils import concordance_index

class NSCLCSurvivalModel:
    """
    Fits a Cox Proportional Hazards model on TCGA clinical cohorts,
    incorporating age, stage, histology (LUAD vs. LUSC), and spatial biomarkers
    (myeloid barrier index and TLS distance score) to project survival curves.
    """
    def __init__(self):
        self.cph = CoxPHFitter()
        self.is_fitted = False
        self.feature_cols = [
            'age', 
            'stage_num', 
            'is_lusc', 
            'log_IFNG', 
            'spatial_myeloid_barrier_index', 
            'tls_distance_score'
        ]

    def _preprocess_cohort(self, cohort_df):
        df = cohort_df.copy()
        
        # Ordinal encode stage
        stage_map = {"Stage I": 1, "Stage II": 2, "Stage III": 3, "Stage IV": 4}
        df['stage_num'] = df['stage'].map(stage_map)
        
        # Binary encode histology: LUSC = 1, LUAD = 0
        df['is_lusc'] = (df['histology'] == 'LUSC').astype(int)
        
        # Log-transform expression
        df['log_IFNG'] = np.log1p(df['IFNG'])
        
        keep_cols = self.feature_cols + ['survival_time', 'event']
        return df[keep_cols]

    def train_and_validate(self, cohort_df, test_size=0.20, random_seed=42):
        processed_df = self._preprocess_cohort(cohort_df)
        
        train_df, test_df = train_test_split(
            processed_df,
            test_size=test_size,
            random_state=random_seed
        )
        
        self.cph.fit(
            train_df,
            duration_col='survival_time',
            event_col='event'
        )
        self.is_fitted = True
        
        train_preds = self.cph.predict_partial_hazard(train_df)
        test_preds = self.cph.predict_partial_hazard(test_df)
        
        train_c_index = concordance_index(
            train_df['survival_time'],
            -train_preds,
            train_df['event']
        )
        test_c_index = concordance_index(
            test_df['survival_time'],
            -test_preds,
            test_df['event']
        )
        
        summary = self.cph.summary[['coef', 'exp(coef)', 'p']]
        
        return {
            "train_c_index": train_c_index,
            "test_c_index": test_c_index,
            "summary_df": summary
        }

    def predict_survival_curves(self, patient_profile, baseline_ifng, perturbed_ifng, 
                                 baseline_barrier, perturbed_barrier, 
                                 baseline_tls_score, perturbed_tls_score):
        """
        Calculates survival function over 60 months comparing baseline vs. perturbed state.
        patient_profile: dict containing {'age': int, 'stage': str, 'histology': str}
        """
        if not self.is_fitted:
            raise RuntimeError("Survival model must be fitted prior to predicting curves.")
            
        stage_map = {"Stage I": 1, "Stage II": 2, "Stage III": 3, "Stage IV": 4}
        stage_num = stage_map.get(patient_profile['stage'], 2)
        is_lusc = 1 if patient_profile['histology'] == 'LUSC' else 0
        
        # 1. Baseline covariates
        base_cov = pd.DataFrame([{
            'age': patient_profile['age'],
            'stage_num': stage_num,
            'is_lusc': is_lusc,
            'log_IFNG': np.log1p(baseline_ifng),
            'spatial_myeloid_barrier_index': baseline_barrier,
            'tls_distance_score': baseline_tls_score
        }])
        
        # 2. Perturbed covariates
        pert_cov = pd.DataFrame([{
            'age': patient_profile['age'],
            'stage_num': stage_num,
            'is_lusc': is_lusc,
            'log_IFNG': np.log1p(perturbed_ifng),
            'spatial_myeloid_barrier_index': perturbed_barrier,
            'tls_distance_score': perturbed_tls_score
        }])
        
        times = np.linspace(0, 60, 61)
        base_surv = self.cph.predict_survival_function(base_cov, times=times)
        pert_surv = self.cph.predict_survival_function(pert_cov, times=times)
        
        curves_df = pd.DataFrame({
            "Month": times,
            "Baseline_Survival": base_surv.iloc[:, 0].values,
            "Counterfactual_Survival": pert_surv.iloc[:, 0].values
        })
        
        return curves_df

if __name__ == "__main__":
    from data_generator import generate_nsclc_tcga_cohort
    cohort = generate_nsclc_tcga_cohort()
    model = NSCLCSurvivalModel()
    metrics = model.train_and_validate(cohort)
    print("Survival Model Fitted. C-Index:", metrics['test_c_index'])
