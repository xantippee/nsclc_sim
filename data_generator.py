import numpy as np
import pandas as pd
from scipy.spatial import distance_matrix

def generate_nsclc_spatial_slide(slide_id, subtype="Immune-Excluded", num_cells=1500, seed=42):
    """
    Generates a synthetic spatial slide for NSCLC biopsy.
    
    Subtypes:
    - Immune-Inflamed (Hot): CD8+ T-cells are intermixed with Tumor cells. Highly mature TLS present.
    - Immune-Excluded: CD8+ T-cells are blocked at the tumor margin by a thick barrier of MDSCs/M2.
      CD20+ B-cells and CD4+ T-cells form spatial TLS clusters in the stroma.
    - Immune-Desert (Cold): Sparse CD8+ T-cells, no TLS, low cellular density.
    """
    np.random.seed(seed + hash(slide_id) % 1000)
    
    # 1. Coordinates: Random 2D coordinates in 1200x1200 micrometer area
    coords = np.random.uniform(0, 1200, size=(num_cells, 2))
    
    # 2. Define Tumor nest center points
    num_nests = 3
    nest_centers = np.random.uniform(300, 900, size=(num_nests, 2))
    dists_to_nests = distance_matrix(coords, nest_centers)
    min_dist_to_nest = dists_to_nests.min(axis=1)
    
    # Define tumor nests zone and boundary zone (the "myeloid barrier ring" from 100 to 180um of center)
    is_tumor = min_dist_to_nest < 130.0
    is_barrier_zone = (min_dist_to_nest >= 130.0) & (min_dist_to_nest < 190.0)
    
    # 3. Define TLS cluster center points in stroma (far from tumor centers)
    # Only present in Inflamed and Excluded subtypes
    tls_centers = []
    if subtype != "Immune-Desert":
        # Find points far from tumor nests
        candidate_coords = np.random.uniform(100, 1100, size=(50, 2))
        nest_dists = distance_matrix(candidate_coords, nest_centers).min(axis=1)
        valid_coords = candidate_coords[nest_dists > 300]
        if len(valid_coords) >= 2:
            tls_centers = valid_coords[:2]
            
    if len(tls_centers) > 0:
        dists_to_tls = distance_matrix(coords, tls_centers)
        min_dist_to_tls = dists_to_tls.min(axis=1)
        is_tls_zone = min_dist_to_tls < 80.0
    else:
        is_tls_zone = np.zeros(num_cells, dtype=bool)
        
    cell_types = []
    for idx in range(num_cells):
        r = np.random.rand()
        
        # 1. If in TLS Zone (B-cells, CD4+ T-cells clustering)
        if is_tls_zone[idx] and subtype != "Immune-Desert":
            if r < 0.50:
                cell_types.append("CD20_B")  # B-cells form the follicle core
            elif r < 0.85:
                cell_types.append("CD4_T")   # CD4 helper T-cells surround them
            elif r < 0.95:
                cell_types.append("CD8_T")
            else:
                cell_types.append("Stroma")
                
        # 2. If in Tumor Zone
        elif is_tumor[idx]:
            if subtype == "Immune-Inflamed":
                # Hot tumor: Tumor cells intermixed with CD8+ T-cells
                if r < 0.55:
                    cell_types.append("Tumor")
                elif r < 0.85:
                    cell_types.append("CD8_T")
                else:
                    cell_types.append("Stroma")
            else:
                # Excluded/Desert: purely tumor cells and fibroblasts, no T-cells
                if r < 0.85:
                    cell_types.append("Tumor")
                else:
                    cell_types.append("Stroma")
                    
        # 3. If in Boundary Zone (The Barrier)
        elif is_barrier_zone[idx]:
            if subtype == "Immune-Excluded":
                # Excluded: Thick ring of MDSCs and M2 Macrophages trapping CD8+ T-cells
                if r < 0.40:
                    cell_types.append("MDSC")
                elif r < 0.75:
                    cell_types.append("Macrophage_M2")
                elif r < 0.90:
                    cell_types.append("CD8_T") # Trapped at the margin
                else:
                    cell_types.append("Stroma")
            elif subtype == "Immune-Inflamed":
                # Inflamed: CD8+ T-cells freely passing through
                if r < 0.50:
                    cell_types.append("CD8_T")
                else:
                    cell_types.append("Stroma")
            else:
                # Desert: Stroma
                cell_types.append("Stroma")
                
        # 4. Standard Stroma Zone
        else:
            if subtype == "Immune-Desert":
                cell_types.append("Stroma")
            elif subtype == "Immune-Excluded":
                # Excluded stroma has scattered T-cells and stroma
                if r < 0.20:
                    cell_types.append("CD8_T")
                elif r < 0.30:
                    cell_types.append("Macrophage_M2")
                else:
                    cell_types.append("Stroma")
            else: # Inflamed
                if r < 0.35:
                    cell_types.append("CD8_T")
                else:
                    cell_types.append("Stroma")
                    
    cell_types = np.array(cell_types)
    
    # Generate marker expression profiles
    cd274 = np.zeros(num_cells)  # PD-L1
    pdcd1 = np.zeros(num_cells)  # PD-1
    ifng = np.zeros(num_cells)   # IFN-gamma
    cxcl13 = np.zeros(num_cells) # Chemokine
    
    for idx in range(num_cells):
        ctype = cell_types[idx]
        if ctype == "Tumor":
            base_pdl1 = 2.0 if subtype == "Immune-Excluded" else 0.5
            cd274[idx] = np.random.lognormal(base_pdl1, 0.4)
            cxcl13[idx] = np.random.lognormal(0.2, 0.2)
        elif ctype == "MDSC" or ctype == "Macrophage_M2":
            cd274[idx] = np.random.lognormal(2.2, 0.3)  # high PD-L1 in boundary shield
        elif ctype == "CD8_T":
            pdcd1[idx] = np.random.lognormal(1.2, 0.4)
            base_ifng = 2.0 if subtype == "Immune-Inflamed" else 0.5
            ifng[idx] = np.random.lognormal(base_ifng, 0.5)
        elif ctype == "CD20_B" or ctype == "CD4_T":
            # Chemokines promoting lymphoid aggregations
            cxcl13[idx] = np.random.lognormal(2.5, 0.3)
            
    df = pd.DataFrame({
        "cell_id": [f"cell_{slide_id}_{i}" for i in range(num_cells)],
        "x": coords[:, 0],
        "y": coords[:, 1],
        "cell_type": cell_types,
        "CD274": cd274,  # PD-L1
        "PDCD1": pdcd1,  # PD-1
        "IFNG": ifng,    # IFN-gamma
        "CXCL13": cxcl13 # Chemokine
    })
    return df

def generate_nsclc_tcga_cohort(num_patients=300, seed=202):
    """
    Generates a synthetic bulk TCGA clinical NSCLC cohort with LUAD vs. LUSC histology splits.
    """
    np.random.seed(seed)
    
    # 60% LUAD (Adenocarcinoma), 40% LUSC (Squamous Cell Carcinoma)
    histologies = np.random.choice(["LUAD", "LUSC"], size=num_patients, p=[0.6, 0.4])
    
    # Subtypes: Inflamed, Excluded, Desert
    subtypes = np.random.choice(
        ["Immune-Inflamed", "Immune-Excluded", "Immune-Desert"],
        size=num_patients,
        p=[0.35, 0.45, 0.20]
    )
    
    age = np.random.normal(67, 8, size=num_patients).astype(int)
    age = np.clip(age, 40, 90)
    
    gender = np.random.choice(["Male", "Female"], size=num_patients)
    stages = np.random.choice(
        ["Stage I", "Stage II", "Stage III", "Stage IV"],
        size=num_patients,
        p=[0.25, 0.30, 0.30, 0.15]
    )
    
    # Expression markers
    cd8a = np.zeros(num_patients)
    cd4 = np.zeros(num_patients)
    cd20 = np.zeros(num_patients)
    ifng = np.zeros(num_patients)
    cd274 = np.zeros(num_patients)
    spatial_myeloid_barrier = np.zeros(num_patients)
    tls_distance_score = np.zeros(num_patients)
    
    for i, (subtype, histology) in enumerate(zip(subtypes, histologies)):
        # LUAD generally has slightly higher baseline lymphoid structures than LUSC
        hist_multiplier = 1.2 if histology == "LUAD" else 0.8
        
        if subtype == "Immune-Inflamed":
            cd8a[i] = np.random.lognormal(3.2, 0.4)
            cd4[i] = np.random.lognormal(3.0, 0.4) * hist_multiplier
            cd20[i] = np.random.lognormal(2.8, 0.5) * hist_multiplier
            ifng[i] = np.random.lognormal(2.8, 0.4)
            cd274[i] = np.random.lognormal(1.5, 0.4)
            spatial_myeloid_barrier[i] = np.random.beta(2, 6) # low barrier
            tls_distance_score[i] = np.random.beta(1.5, 5)   # close to TLS
        elif subtype == "Immune-Excluded":
            cd8a[i] = np.random.lognormal(2.2, 0.5)
            cd4[i] = np.random.lognormal(2.6, 0.4) * hist_multiplier
            cd20[i] = np.random.lognormal(2.5, 0.5) * hist_multiplier
            ifng[i] = np.random.lognormal(1.2, 0.5)
            cd274[i] = np.random.lognormal(3.2, 0.4)          # high barrier PD-L1
            spatial_myeloid_barrier[i] = np.random.beta(6, 2) # high barrier
            tls_distance_score[i] = np.random.beta(4, 3)     # moderate distance
        else: # Desert
            cd8a[i] = np.random.lognormal(1.2, 0.4)
            cd4[i] = np.random.lognormal(1.4, 0.4)
            cd20[i] = np.random.lognormal(1.0, 0.5)
            ifng[i] = np.random.lognormal(0.6, 0.5)
            cd274[i] = np.random.lognormal(1.8, 0.4)
            spatial_myeloid_barrier[i] = np.random.beta(2, 6)
            tls_distance_score[i] = np.random.beta(8, 1)     # very far/absent
            
    # Calculate hazard
    # LUSC has a slightly worse baseline hazard than LUAD
    hist_hazard = 0.3 if histology == "LUSC" else 0.0
    stage_coefs = {"Stage I": -0.6, "Stage II": 0.0, "Stage III": 0.6, "Stage IV": 1.9}
    stage_val = np.array([stage_coefs[s] for s in stages])
    
    log_hazard = (
        0.03 * (age - 67) +
        stage_val +
        hist_hazard +
        1.6 * spatial_myeloid_barrier + 
        0.8 * tls_distance_score - 
        0.7 * np.log1p(ifng)
    )
    
    base_survival_time = 100.0 # scale in months
    hazard = np.exp(log_hazard)
    survival_times = np.random.exponential(base_survival_time / hazard)
    
    # Censoring at 5 years
    max_follow_up = 60.0
    event = (survival_times <= max_follow_up).astype(int)
    survival_times = np.minimum(survival_times, max_follow_up)
    survival_times = np.maximum(survival_times, 1.0)
    
    df = pd.DataFrame({
        "patient_id": [f"TCGA-NSCLC-{i:03d}" for i in range(num_patients)],
        "histology": histologies,
        "subtype": subtypes,
        "age": age,
        "gender": gender,
        "stage": stages,
        "CD8A": cd8a,
        "CD4": cd4,
        "CD20": cd20,
        "CD274": cd274,
        "IFNG": ifng,
        "spatial_myeloid_barrier_index": spatial_myeloid_barrier,
        "tls_distance_score": tls_distance_score,
        "survival_time": survival_times,
        "event": event
    })
    return df

if __name__ == "__main__":
    slide = generate_nsclc_spatial_slide("Slide_1", subtype="Immune-Excluded")
    print("Slide shape:", slide.shape)
    print(slide.head())
    cohort = generate_nsclc_tcga_cohort()
    print("Cohort shape:", cohort.shape)
    print(cohort.head())
