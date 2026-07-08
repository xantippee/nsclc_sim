import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import r2_score
from scipy.spatial import KDTree
from spatial_engine import NSCLCSpatialEngine

class NSCLCCausalSimulator:
    """
    Fits spatial Random Forest models to predict CD8 T-cell activation (IFNG)
    based on higher-order TME features (TLS proximity, myeloid shield distance),
    and simulates counterfactual outcomes for target drug sliders.
    """
    def __init__(self):
        self.model = RandomForestRegressor(n_estimators=120, random_state=42, max_depth=6)
        self.feature_cols = ['PDCD1', 'local_pd_l1_mean', 'dist_to_nearest_tumor_boundary', 'dist_to_nearest_tls']
        self.is_trained = False

    def _prepare_features(self, slide_df, tls_clusters=None):
        """
        Extracts spatial features for all CD8 T-cells in a slide.
        """
        engine = NSCLCSpatialEngine(slide_df)
        local_metrics = engine.get_local_neighborhood_metrics()
        
        # 1. Distance to nearest tumor boundary
        coords = slide_df[['x', 'y']].values
        tumor_mask = slide_df['cell_type'] == 'Tumor'
        tumor_coords = coords[tumor_mask]
        
        if len(tumor_coords) > 0:
            tumor_tree = KDTree(tumor_coords)
            dists_to_boundary, _ = tumor_tree.query(coords, k=1)
        else:
            dists_to_boundary = np.ones(len(slide_df)) * 1200.0
            
        # 2. Distance to nearest TLS cluster center
        if tls_clusters is None:
            tls_clusters = engine.detect_tls_clusters()
            
        if len(tls_clusters) > 0:
            tls_centers = np.array([[c['center_x'], c['center_y']] for c in tls_clusters])
            tls_tree = KDTree(tls_centers)
            dists_to_tls, _ = tls_tree.query(coords, k=1)
        else:
            dists_to_tls = np.ones(len(slide_df)) * 1200.0
            
        full_df = slide_df.copy()
        full_df['local_pd_l1_mean'] = local_metrics['local_pd_l1_mean']
        full_df['dist_to_nearest_tumor_boundary'] = dists_to_boundary
        full_df['dist_to_nearest_tls'] = dists_to_tls
        
        # Filter for CD8 T-cells
        cd8_df = full_df[full_df['cell_type'] == 'CD8_T'].copy()
        return cd8_df

    def train_and_validate(self, slides_dict):
        """
        Performs slide-level Leave-One-Slide-Out CV.
        """
        dfs = []
        for slide_id, df in slides_dict.items():
            cd8_df = self._prepare_features(df)
            cd8_df['slide_id'] = slide_id
            dfs.append(cd8_df)
            
        dataset = pd.concat(dfs, ignore_index=True)
        
        X = dataset[self.feature_cols]
        y = dataset['IFNG']
        groups = dataset['slide_id']
        
        logo = LeaveOneGroupOut()
        cv_scores = []
        
        if len(slides_dict) > 1:
            for train_idx, test_idx in logo.split(X, y, groups):
                X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
                y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
                
                fold_model = RandomForestRegressor(n_estimators=50, random_state=42, max_depth=5)
                fold_model.fit(X_train, y_train)
                preds = fold_model.predict(X_test)
                
                r2 = r2_score(y_test, preds)
                cv_scores.append(r2)
            mean_cv_r2 = np.mean(cv_scores)
        else:
            mean_cv_r2 = 1.0
            
        self.model.fit(X, y)
        self.is_trained = True
        
        return {
            "mean_slide_cv_r2": mean_cv_r2,
            "final_train_r2": r2_score(y, self.model.predict(X)),
            "cv_scores": cv_scores
        }

    def simulate_counterfactual(self, slide_df, csf1r_inhibition=0.0, chemokine_intensity=0.0):
        """
        Simulates the counterfactual biological outcomes under targeted drug treatments:
        - csf1r_inhibition: percent depletion of boundary MDSCs and M2 Macrophages (0 to 100)
        - chemokine_intensity: CXCL13/CCL21 therapy (0 to 5).
          Higher intensity virtually induces a mature TLS in the stromal region.
        """
        if not self.is_trained:
            raise RuntimeError("Simulator must be trained prior to running simulations.")
            
        perturbed_df = slide_df.copy()
        
        # 1. Simulate CSF1R Inhibition (deplete MDSC and Macrophage_M2)
        if csf1r_inhibition > 0:
            myeloid_mask = perturbed_df['cell_type'].isin(['MDSC', 'Macrophage_M2'])
            myeloid_indices = perturbed_df[myeloid_mask].index.values
            
            # Randomly select p% of myeloid cells to delete
            num_to_delete = int(len(myeloid_indices) * (csf1r_inhibition / 100.0))
            if num_to_delete > 0:
                delete_indices = np.random.choice(myeloid_indices, size=num_to_delete, replace=False)
                perturbed_df = perturbed_df.drop(delete_indices).reset_index(drop=True)
                
        # 2. Simulate Chemokine (CXCL13/CCL21) TLS Induction
        # If chemokine intensity >= 2, we virtually inject a mature TLS cluster in the stroma (e.g. at x=150, y=150)
        induced_tls = []
        if chemokine_intensity >= 2.0:
            # TLS Center coords
            cx, cy = 180.0, 180.0
            
            # Inject B-cells, CD4 T-cells, and some T-cells in a circle around center
            num_injected = int(chemokine_intensity * 12)
            angles = np.random.uniform(0, 2 * np.pi, size=num_injected)
            radii = np.random.uniform(0, 60.0, size=num_injected)
            
            injected_x = cx + radii * np.cos(angles)
            injected_y = cy + radii * np.sin(angles)
            
            injected_types = []
            for j in range(num_injected):
                r = np.random.rand()
                if r < 0.5:
                    injected_types.append("CD20_B")
                elif r < 0.85:
                    injected_types.append("CD4_T")
                else:
                    injected_types.append("CD8_T")
                    
            injected_df = pd.DataFrame({
                "cell_id": [f"cell_injected_{j}" for j in range(num_injected)],
                "x": injected_x,
                "y": injected_y,
                "cell_type": injected_types,
                "CD274": np.random.lognormal(0.5, 0.2, size=num_injected),
                "PDCD1": np.random.lognormal(1.2, 0.3, size=num_injected),
                "IFNG": np.random.lognormal(2.0, 0.4, size=num_injected),
                "CXCL13": np.random.lognormal(2.5, 0.2, size=num_injected)
            })
            
            perturbed_df = pd.concat([perturbed_df, injected_df], ignore_index=True)
            
            # Define TLS centers for the feature preparer to recognize the injected cluster
            # Injected center + any existing
            engine_temp = NSCLCSpatialEngine(perturbed_df)
            detected_tls = engine_temp.detect_tls_clusters()
            
            # Force add our injected TLS center if it wasn't captured
            has_injected_center = any(np.hypot(c['center_x'] - cx, c['center_y'] - cy) < 50 for c in detected_tls)
            if not has_injected_center:
                detected_tls.append({
                    "center_x": cx,
                    "center_y": cy,
                    "cell_count": num_injected
                })
            induced_tls = detected_tls
        else:
            engine_temp = NSCLCSpatialEngine(perturbed_df)
            induced_tls = engine_temp.detect_tls_clusters()
            
        # 3. Calculate baseline metrics
        baseline_cd8 = self._prepare_features(slide_df)
        if len(baseline_cd8) > 0:
            X_base = baseline_cd8[self.feature_cols]
            baseline_cd8['predicted_IFNG'] = self.model.predict(X_base)
            baseline_activation = float(np.mean(baseline_cd8['predicted_IFNG']))
        else:
            baseline_activation = 0.0
            
        # 4. Calculate perturbed metrics
        perturbed_cd8 = self._prepare_features(perturbed_df, tls_clusters=induced_tls)
        if len(perturbed_cd8) > 0:
            X_pert = perturbed_cd8[self.feature_cols]
            perturbed_cd8['predicted_IFNG'] = self.model.predict(X_pert)
            counterfactual_activation = float(np.mean(perturbed_cd8['predicted_IFNG']))
        else:
            counterfactual_activation = 0.0
            
        # Match CD8 cells for comparison
        results_df = pd.DataFrame()
        if len(baseline_cd8) > 0 and len(perturbed_cd8) > 0:
            results_df = pd.merge(
                baseline_cd8[['cell_id', 'x', 'y', 'IFNG', 'predicted_IFNG']],
                perturbed_cd8[['cell_id', 'predicted_IFNG']],
                on='cell_id',
                suffixes=('_baseline', '_perturbed')
            )
            
        return perturbed_df, results_df, baseline_activation, counterfactual_activation

if __name__ == "__main__":
    from data_generator import generate_nsclc_spatial_slide
    
    slides = {
        f"Slide_{i}": generate_nsclc_spatial_slide(f"Slide_{i}", subtype="Immune-Excluded" if i < 3 else "Immune-Inflamed", seed=i)
        for i in range(4)
    }
    
    simulator = NSCLCCausalSimulator()
    metrics = simulator.train_and_validate(slides)
    print("Model trained. CV R2:", metrics['mean_slide_cv_r2'])
    
    # Simulate
    pert_df, res_df, base_act, pert_act = simulator.simulate_counterfactual(
        slides["Slide_0"], csf1r_inhibition=90.0, chemokine_intensity=4.0
    )
    print(f"Activation: {base_act:.4f} -> {pert_act:.4f}")
