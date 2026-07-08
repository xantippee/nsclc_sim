import unittest
import numpy as np
import pandas as pd
import networkx as nx
from data_generator import generate_nsclc_spatial_slide, generate_nsclc_tcga_cohort
from spatial_engine import NSCLCSpatialEngine
from causal_simulator import NSCLCCausalSimulator
from survival_model import NSCLCSurvivalModel

class TestNSCLCPipeline(unittest.TestCase):
    
    @classmethod
    def setUpClass(cls):
        # Generate spatial test slides and TCGA cohorts
        cls.slide_df = generate_nsclc_spatial_slide("Slide_Test", subtype="Immune-Excluded", num_cells=300, seed=42)
        cls.cohort_df = generate_nsclc_tcga_cohort(num_patients=50, seed=42)
        
        cls.slides_dict = {
            "Slide_1": generate_nsclc_spatial_slide("Slide_1", subtype="Immune-Excluded", num_cells=200, seed=1),
            "Slide_2": generate_nsclc_spatial_slide("Slide_2", subtype="Immune-Inflamed", num_cells=200, seed=2)
        }

    def test_data_generation(self):
        """Verify NSCLC spatial data structure and clinical cohort columns."""
        # Spatial Slide
        self.assertIn("cell_id", self.slide_df.columns)
        self.assertIn("cell_type", self.slide_df.columns)
        self.assertIn("CXCL13", self.slide_df.columns)
        self.assertEqual(len(self.slide_df), 300)
        
        # TCGA Cohort
        self.assertIn("patient_id", self.cohort_df.columns)
        self.assertIn("histology", self.cohort_df.columns)
        self.assertIn("spatial_myeloid_barrier_index", self.cohort_df.columns)
        self.assertIn("tls_distance_score", self.cohort_df.columns)
        self.assertEqual(len(self.cohort_df), 50)

    def test_spatial_engine_tls_and_boundary(self):
        """Verify DBSCAN TLS clustering and tumor boundary shield calculations."""
        # Inject artificial TLS-like coordinates to ensure clustering triggers
        test_df = self.slide_df.copy()
        for idx in range(15):
            test_df.loc[idx, 'cell_type'] = 'CD20_B'
            test_df.loc[idx, 'x'] = 150.0 + np.random.uniform(-5, 5)
            test_df.loc[idx, 'y'] = 150.0 + np.random.uniform(-5, 5)
            
        engine = NSCLCSpatialEngine(test_df, search_radius=40.0, k_neighbors=4)
        
        # 1. Graph checks
        self.assertEqual(len(engine.graph.nodes), 300)
        
        # 2. TLS detection (DBSCAN)
        clusters = engine.detect_tls_clusters(eps=50.0, min_samples=10)
        self.assertGreaterEqual(len(clusters), 1)
        self.assertIn("center_x", clusters[0])
        self.assertIn("b_cell_count", clusters[0])
        
        # 3. Boundary barrier index
        barrier_index, boundary_cells = engine.compute_boundary_myeloid_barrier(boundary_width=50.0)
        self.assertGreaterEqual(barrier_index, 0.0)
        self.assertLessEqual(barrier_index, 1.0)
        
        # 4. Biomarkers aggregation
        biomarkers = engine.compute_nsclc_biomarkers()
        self.assertIn("tls_count", biomarkers)
        self.assertIn("tls_distance_score", biomarkers)
        self.assertIn("spatial_myeloid_barrier_index", biomarkers)

    def test_causal_simulator(self):
        """Test model training and counterfactual drug perturbations (CSF1R & Chemokine)."""
        simulator = NSCLCCausalSimulator()
        
        # Fit models
        metrics = simulator.train_and_validate(self.slides_dict)
        self.assertTrue(simulator.is_trained)
        self.assertIn("mean_slide_cv_r2", metrics)
        
        # Simulate counterfactual therapy: CSF1R myeloid depletion + Chemokine recruitment
        pert_df, res_df, base_act, pert_act = simulator.simulate_counterfactual(
            self.slide_df,
            csf1r_inhibition=80.0,
            chemokine_intensity=3.0
        )
        
        # Assertions
        # Myeloid cells should be depleted
        base_myeloids = np.sum(self.slide_df['cell_type'].isin(['MDSC', 'Macrophage_M2']))
        pert_myeloids = np.sum(pert_df['cell_type'].isin(['MDSC', 'Macrophage_M2']))
        self.assertLess(pert_myeloids, base_myeloids)
        
        # Chemokine intensity >= 2 should inject cells
        self.assertGreater(len(pert_df), len(self.slide_df) - base_myeloids)
        self.assertIsInstance(base_act, float)
        self.assertIsInstance(pert_act, float)

    def test_survival_model(self):
        """Test Cox hazards regression and LUAD vs. LUSC histology splits."""
        model = NSCLCSurvivalModel()
        
        # Fit Cox model
        metrics = model.train_and_validate(self.cohort_df)
        self.assertTrue(model.is_fitted)
        self.assertIn("test_c_index", metrics)
        
        # Predict survival shifts for LUAD and LUSC
        patient_luad = {"age": 65, "stage": "Stage III", "histology": "LUAD"}
        curves_luad = model.predict_survival_curves(
            patient_profile=patient_luad,
            baseline_ifng=1.0, perturbed_ifng=3.0,
            baseline_barrier=0.8, perturbed_barrier=0.2,
            baseline_tls_score=0.7, perturbed_tls_score=0.2
        )
        
        self.assertEqual(len(curves_luad), 61)
        self.assertIn("Baseline_Survival", curves_luad.columns)
        self.assertIn("Counterfactual_Survival", curves_luad.columns)

if __name__ == "__main__":
    unittest.main()
