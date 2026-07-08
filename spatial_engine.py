import numpy as np
import pandas as pd
import networkx as nx
from scipy.spatial import KDTree
from sklearn.cluster import DBSCAN

class NSCLCSpatialEngine:
    """
    Analyzes NSCLC tissue layouts to detect Tertiary Lymphoid Structures (TLS)
    via DBSCAN clustering and quantifies tumor-stroma boundary myeloid shields.
    """
    def __init__(self, cell_df, search_radius=50.0, k_neighbors=6):
        self.cell_df = cell_df.copy()
        self.radius = search_radius
        self.k = k_neighbors
        self.coords = self.cell_df[['x', 'y']].values
        self.kdtree = KDTree(self.coords)
        self.graph = self._build_graph()

    def _build_graph(self):
        G = nx.Graph()
        num_cells = len(self.cell_df)
        
        # Add nodes with attributes
        for idx, row in self.cell_df.iterrows():
            G.add_node(
                idx,
                cell_id=row['cell_id'],
                x=row['x'],
                y=row['y'],
                cell_type=row['cell_type'],
                CD274=row['CD274'],
                PDCD1=row['PDCD1'],
                IFNG=row['IFNG'],
                CXCL13=row['CXCL13']
            )
            
        distances, indices = self.kdtree.query(self.coords, k=self.k + 1)
        for i in range(num_cells):
            for neighbor_rank in range(1, self.k + 1):
                neighbor_idx = indices[i, neighbor_rank]
                dist = distances[i, neighbor_rank]
                G.add_edge(i, neighbor_idx, weight=dist)
                
        return G

    def detect_tls_clusters(self, eps=70.0, min_samples=12):
        """
        Uses DBSCAN to cluster CD20_B and CD4_T cells, representing mature TLS.
        Returns a list of dictionaries with TLS coordinates and cell counts.
        """
        # Filter B-cells and CD4 T-cells
        tls_cells_mask = self.cell_df['cell_type'].isin(['CD20_B', 'CD4_T'])
        tls_df = self.cell_df[tls_cells_mask].copy()
        
        if len(tls_df) < min_samples:
            return []
            
        tls_coords = tls_df[['x', 'y']].values
        
        # Run DBSCAN
        db = DBSCAN(eps=eps, min_samples=min_samples).fit(tls_coords)
        labels = db.labels_
        
        tls_df['cluster_label'] = labels
        unique_labels = set(labels) - {-1} # Ignore noise
        
        clusters = []
        for label in unique_labels:
            cluster_df = tls_df[tls_df['cluster_label'] == label]
            cluster_coords = cluster_df[['x', 'y']].values
            center = cluster_coords.mean(axis=0)
            
            clusters.append({
                "label": int(label),
                "center_x": float(center[0]),
                "center_y": float(center[1]),
                "cell_count": len(cluster_df),
                "b_cell_count": int(np.sum(cluster_df['cell_type'] == 'CD20_B')),
                "cd4_count": int(np.sum(cluster_df['cell_type'] == 'CD4_T')),
                "coordinates": cluster_coords.tolist()
            })
            
        return clusters

    def compute_boundary_myeloid_barrier(self, boundary_width=45.0):
        """
        Finds cells in the stroma directly adjacent to tumor clusters,
        and computes the ratio of immunosuppressive MDSCs and M2 Macrophages.
        """
        tumor_mask = self.cell_df['cell_type'] == 'Tumor'
        tumor_coords = self.coords[tumor_mask]
        
        if len(tumor_coords) == 0:
            return 0.0, []
            
        # For all non-tumor cells, query distance to nearest tumor cell
        non_tumor_df = self.cell_df[~tumor_mask].copy()
        non_tumor_coords = non_tumor_df[['x', 'y']].values
        
        tumor_tree = KDTree(tumor_coords)
        dists, _ = tumor_tree.query(non_tumor_coords, k=1)
        
        # Boundary zone defined as stromal/immune cells within boundary_width of tumor
        is_boundary = dists <= boundary_width
        boundary_df = non_tumor_df[is_boundary].copy()
        
        if len(boundary_df) == 0:
            return 0.0, []
            
        # Count suppressive cells at boundary
        mdsc_count = np.sum(boundary_df['cell_type'] == 'MDSC')
        m2_count = np.sum(boundary_df['cell_type'] == 'Macrophage_M2')
        total_boundary_cells = len(boundary_df)
        
        myeloid_barrier_index = (mdsc_count + m2_count) / max(1, total_boundary_cells)
        boundary_cell_ids = boundary_df['cell_id'].tolist()
        
        return float(myeloid_barrier_index), boundary_cell_ids

    def get_local_neighborhood_metrics(self):
        """
        Calculates local neighborhood densities for every cell.
        """
        indices_list = self.kdtree.query_ball_point(self.coords, r=self.radius)
        
        neighborhood_features = []
        for i, neighbor_indices in enumerate(indices_list):
            neighbor_indices = [idx for idx in neighbor_indices if idx != i]
            
            if not neighbor_indices:
                neighborhood_features.append({
                    "neighbor_count": 0,
                    "local_pd_l1_mean": 0.0,
                    "m2_neighbor_ratio": 0.0
                })
                continue
                
            neighbor_types = self.cell_df.iloc[neighbor_indices]['cell_type'].values
            neighbor_pdl1 = self.cell_df.iloc[neighbor_indices]['CD274'].values
            
            myeloid_count = np.sum(np.isin(neighbor_types, ['Macrophage_M2', 'MDSC']))
            
            neighborhood_features.append({
                "neighbor_count": len(neighbor_indices),
                "local_pd_l1_mean": float(np.mean(neighbor_pdl1)),
                "m2_neighbor_ratio": float(myeloid_count / len(neighbor_indices))
            })
            
        return pd.DataFrame(neighborhood_features)

    def compute_nsclc_biomarkers(self):
        """
        Calculates all high-order spatial biomarkers.
        """
        # 1. TLS clusters
        tls_clusters = self.detect_tls_clusters()
        
        # 2. Myeloid barrier at tumor margin
        myeloid_barrier_idx, boundary_ids = self.compute_boundary_myeloid_barrier()
        
        # 3. Median distance from tumor cells to nearest TLS cluster center
        tumor_mask = self.cell_df['cell_type'] == 'Tumor'
        tumor_coords = self.coords[tumor_mask]
        
        if len(tls_clusters) > 0 and len(tumor_coords) > 0:
            tls_centers = np.array([[c['center_x'], c['center_y']] for c in tls_clusters])
            tls_tree = KDTree(tls_centers)
            distances, _ = tls_tree.query(tumor_coords, k=1)
            median_tls_distance = float(np.median(distances))
        else:
            median_tls_distance = 1200.0 # Upper bound if desert
            
        # Normalize TLS distance score to range 0 to 1
        tls_distance_score = float(1 / (1 + np.exp(-(median_tls_distance - 400) / 100)))
        
        return {
            "tls_count": len(tls_clusters),
            "median_tls_distance": median_tls_distance,
            "tls_distance_score": tls_distance_score,
            "spatial_myeloid_barrier_index": myeloid_barrier_idx,
            "boundary_cell_count": len(boundary_ids)
        }

if __name__ == "__main__":
    from data_generator import generate_nsclc_spatial_slide
    df = generate_nsclc_spatial_slide("Slide_Test", subtype="Immune-Excluded")
    engine = NSCLCSpatialEngine(df)
    
    biomarkers = engine.compute_nsclc_biomarkers()
    print("NSCLC Spatial Biomarkers:")
    for k, v in biomarkers.items():
        print(f" - {k}: {v:.4f}")
        
    clusters = engine.detect_tls_clusters()
    print(f"\nDetected {len(clusters)} TLS clusters.")
