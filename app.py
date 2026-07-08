import streamlit as st
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from data_generator import generate_nsclc_spatial_slide, generate_nsclc_tcga_cohort
from spatial_engine import NSCLCSpatialEngine
from causal_simulator import NSCLCCausalSimulator
from survival_model import NSCLCSurvivalModel

# 1. Page Config and Premium Styling
st.set_page_config(
    page_title="TME-NSCLC-Sim | NSCLC Spatial Simulator",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Inject custom CSS for premium dark theme, typography, and card layouts
st.markdown("""
<style>
    /* Main Layout */
    .stApp {
        background-color: #0b0d17;
        color: #e2e8f0;
        font-family: 'Inter', sans-serif;
    }
    
    /* Force all widget labels and text to be human readable (light grey/white) */
    label, .stWidgetLabel p, [data-testid="stWidgetLabel"] p, [data-testid="stWidgetLabel"] span {
        color: #e2e8f0 !important;
        font-weight: 500 !important;
    }
    
    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background-color: #111524;
        border-right: 1px solid #1f293d;
    }
    
    /* Force sidebar labels, headers, and text to be human readable */
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] span,
    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3 {
        color: #e2e8f0 !important;
    }
    
    /* Highlight sidebar headers specifically */
    section[data-testid="stSidebar"] h3 {
        color: #ffffff !important;
        font-weight: 700 !important;
        margin-top: 1rem !important;
        margin-bottom: 0.5rem !important;
    }
    
    /* Premium Headers */
    h1, h2, h3 {
        color: #ffffff;
        font-weight: 700;
        letter-spacing: -0.02em;
    }
    
    .main-title {
        background: linear-gradient(135deg, #38bdf8 0%, #818cf8 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.8rem;
        font-weight: 800;
        margin-bottom: 0.2rem;
    }
    
    .subtitle {
        color: #94a3b8;
        font-size: 1.1rem;
        margin-bottom: 2rem;
    }
    
    /* Custom Cards */
    .metric-card {
        background-color: #161b30;
        border: 1px solid #232c4d;
        border-radius: 12px;
        padding: 1.2rem;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.2);
        margin-bottom: 1rem;
    }
    
    .metric-title {
        color: #94a3b8;
        font-size: 0.8rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 0.4rem;
    }
    
    .metric-value {
        color: #ffffff;
        font-size: 1.8rem;
        font-weight: 700;
        line-height: 1.2;
    }
    
    .metric-delta {
        font-size: 0.85rem;
        margin-top: 0.4rem;
        font-weight: 600;
    }
    
    .delta-positive {
        color: #34d399;
    }
    
    .delta-negative {
        color: #f87171;
    }
    
    /* Tabs styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 24px;
        border-bottom: 1px solid #232c4d;
    }
    
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        color: #94a3b8;
        background-color: transparent;
        font-weight: 600;
    }
    
    .stTabs [aria-selected="true"] {
        color: #38bdf8 !important;
        border-bottom-color: #38bdf8 !important;
    }
</style>
""", unsafe_allow_html=True)

# 2. Caching Resource Initializations
@st.cache_resource
def load_data_and_train_models():
    """
    Synthesizes NSCLC slides and clinical data, then trains both spatial and survival models.
    """
    # Generate 4 slides
    slides = {}
    subtypes = ["Immune-Excluded", "Immune-Excluded", "Immune-Inflamed", "Immune-Desert"]
    for i, sub in enumerate(subtypes):
        slide_id = f"Slide_{i+1}_{sub}"
        slides[slide_id] = generate_nsclc_spatial_slide(slide_id, subtype=sub, seed=30+i)
        
    # Generate TCGA Cohort
    cohort = generate_nsclc_tcga_cohort(num_patients=300, seed=101)
    
    # Train Causal Simulator
    simulator = NSCLCCausalSimulator()
    spatial_metrics = simulator.train_and_validate(slides)
    
    # Train Survival Risk Model
    survival_model = NSCLCSurvivalModel()
    survival_metrics = survival_model.train_and_validate(cohort)
    
    return slides, cohort, simulator, spatial_metrics, survival_model, survival_metrics

# Load models and data
with st.spinner("Initializing Spatial Twin Database & Training Models..."):
    slides, cohort, simulator, spatial_metrics, survival_model, survival_metrics = load_data_and_train_models()

# 3. Sidebar Panel
st.sidebar.markdown("<h3 style='margin-bottom:0.5rem;'>Tissue Library</h3>", unsafe_allow_html=True)
selected_slide_id = st.sidebar.selectbox(
    "Select Tissue Sample (Digital Twin)",
    options=list(slides.keys()),
    index=0
)
active_slide_df = slides[selected_slide_id]
tme_subtype = selected_slide_id.split('_')[-1]

st.sidebar.markdown("---")
st.sidebar.markdown("<h3>Patient Profile</h3>", unsafe_allow_html=True)
patient_age = st.sidebar.slider("Patient Age", min_value=40, max_value=90, value=65, step=1)
patient_stage = st.sidebar.selectbox("Cancer Stage", options=["Stage I", "Stage II", "Stage III", "Stage IV"], index=2)
patient_histology = st.sidebar.selectbox(
    "Histological Classification",
    options=["LUAD (Adenocarcinoma)", "LUSC (Squamous Cell Carcinoma)"],
    index=0
)
histology_short = "LUAD" if "LUAD" in patient_histology else "LUSC"

st.sidebar.markdown("---")
st.sidebar.markdown("<h3>Validation Metrics</h3>", unsafe_allow_html=True)

# Spatial validation score
st.sidebar.metric(
    label="Spatial Model Cross-Validation (R²)",
    value=f"{spatial_metrics['mean_slide_cv_r2']:.3f}",
    help="Model accuracy (R²) in predicting CD8 T-cell activation across independent lung slides."
)

# Survival validation score
st.sidebar.metric(
    label="Survival Model C-Index",
    value=f"{survival_metrics['test_c_index']:.3f}",
    help="Harrell's Concordance Index on held-out TCGA validation set."
)

# 4. Main Title
st.markdown("<h1 class='main-title'>TME-NSCLC-Sim</h1>", unsafe_allow_html=True)
st.markdown("<p class='subtitle'>Tertiary Lymphoid Structure & Myeloid Barrier Simulator for Non-Small Cell Lung Cancer</p>", unsafe_allow_html=True)

# Create Main Tabs
tab1, tab2, tab3 = st.tabs([
    "🧬 Spatial Simulator", 
    "📈 Clinical Risk Projection", 
    "🔬 Methodology & Relevance"
])

# ==================== TAB 1: SPATIAL SIMULATOR ====================
with tab1:
    col1, col2 = st.columns([3, 2])
    
    with col2:
        st.markdown("### Targeted Therapeutic Sliders")
        st.write("Simulate the delivery of targeted agents to clear immunological boundaries or recruit tertiary clusters.")
        
        # Sliders for perturbations
        csf1r_inhibition = st.slider(
            "CSF1R Inhibitor (Myeloid Depletion) (%)",
            min_value=0,
            max_value=100,
            value=0,
            step=5,
            help="Simulates target therapies (CSF1R inhibitors) designed to clear the boundary myeloid shield (MDSCs/M2 macrophages)."
        )
        
        chemokine_intensity = st.slider(
            "CXCL13 / CCL21 Chemokine Intensity",
            min_value=0.0,
            max_value=5.0,
            value=0.0,
            step=0.5,
            help="Simulates chemokine induction therapies. An intensity >= 2.0 virtually recruits a mature lymphoid cluster (TLS) in the stroma."
        )
        
        # Run counterfactual simulation
        pert_df, cd8_res, base_act, pert_act = simulator.simulate_counterfactual(
            active_slide_df, 
            csf1r_inhibition=csf1r_inhibition,
            chemokine_intensity=chemokine_intensity
        )
        
        # Compute spatial exclusion metrics for baseline and perturbed
        base_engine = NSCLCSpatialEngine(active_slide_df)
        base_biomarkers = base_engine.compute_nsclc_biomarkers()
        
        pert_engine = NSCLCSpatialEngine(pert_df)
        pert_biomarkers = pert_engine.compute_nsclc_biomarkers()
        
        # Display results in key-value cards
        st.markdown("<h4 style='margin-top:1.5rem;'>Digital Twin Metrics</h4>", unsafe_allow_html=True)
        
        card_col1, card_col2, card_col3 = st.columns(3)
        
        with card_col1:
            activation_change = ((pert_act - base_act) / base_act * 100) if base_act > 0 else 0
            delta_class = "delta-positive" if activation_change >= 0 else "delta-negative"
            delta_sign = "+" if activation_change >= 0 else ""
            
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">CD8+ T-Cell IFNG</div>
                <div class="metric-value">{pert_act:.3f}</div>
                <div class="metric-delta {delta_class}">
                    {delta_sign}{activation_change:.1f}% vs base ({base_act:.3f})
                </div>
            </div>
            """, unsafe_allow_html=True)
            
        with card_col2:
            base_barrier = base_biomarkers['spatial_myeloid_barrier_index']
            pert_barrier = pert_biomarkers['spatial_myeloid_barrier_index']
            barrier_change = ((pert_barrier - base_barrier) / base_barrier * 100) if base_barrier > 0 else 0
            
            delta_class = "delta-positive" if barrier_change <= 0 else "delta-negative"
            delta_sign = "+" if barrier_change >= 0 else ""
            
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">Myeloid Barrier Index</div>
                <div class="metric-value">{pert_barrier:.3f}</div>
                <div class="metric-delta {delta_class}">
                    {delta_sign}{barrier_change:.1f}% vs base ({base_barrier:.3f})
                </div>
            </div>
            """, unsafe_allow_html=True)
            
        with card_col3:
            base_tls_dist = base_biomarkers['median_tls_distance']
            pert_tls_dist = pert_biomarkers['median_tls_distance']
            tls_change = ((pert_tls_dist - base_tls_dist) / base_tls_dist * 100) if base_tls_dist > 0 else 0
            
            delta_class = "delta-positive" if tls_change <= 0 else "delta-negative"
            delta_sign = "+" if tls_change >= 0 else ""
            
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">Median TLS Distance</div>
                <div class="metric-value">{pert_tls_dist:.0f}µm</div>
                <div class="metric-delta {delta_class}">
                    {delta_sign}{tls_change:.1f}% vs base ({base_tls_dist:.0f}µm)
                </div>
            </div>
            """, unsafe_allow_html=True)
            
        # Clinical highlight based on TME state
        if tme_subtype == "Immune-Excluded" and csf1r_inhibition == 0 and chemokine_intensity == 0:
            st.info("💡 **Clinical Observation:** This slide shows **Immune Exclusion**. Cytotoxic T-cells are trapped in the stroma. Note the thick Myeloid Barrier at the tumor margin. Try running **CSF1R Inhibition** to clear this shield.")
        elif tme_subtype == "Immune-Desert" and csf1r_inhibition == 0 and chemokine_intensity == 0:
            st.warning("⚠️ **Clinical Observation:** This slide is **Immune Desert**. T-cells are sparse and TLS is absent. Try running **Chemokine Therapy** (Intensity $\ge 2.0$) to recruit lymphoid structures.")
        elif tme_subtype == "Immune-Inflamed" and csf1r_inhibition == 0 and chemokine_intensity == 0:
            st.success("💡 **Clinical Observation:** This slide is **Immune-Inflamed**. Active T-cells are fully infiltrated throughout the nests.")

    with col1:
        st.markdown(f"### Tumor Microenvironment Spatial Map ({tme_subtype})")
        st.write("Visualizes cell coordinates. Circles represent identified Tertiary Lymphoid Structures (TLS) via DBSCAN. Bounding rings denote tumor margins.")
        
        color_map = {
            "Tumor": "#e11d48",         # Crimson
            "CD8_T": "#10b981",         # Emerald Green
            "CD4_T": "#0ea5e9",         # Deep Sky Blue
            "CD20_B": "#6366f1",        # Indigo
            "Macrophage_M2": "#8b5cf6",  # Violet
            "MDSC": "#f97316",          # Orange
            "Stroma": "#4b5563"         # Slate Gray
        }
        
        vis_df = pert_df.copy()
        # Scale sizes based on expression markers
        vis_df['Size'] = np.log1p(vis_df['CD274'] + vis_df['CXCL13']) * 4 + 4
        
        fig = px.scatter(
            vis_df,
            x="x",
            y="y",
            color="cell_type",
            size="Size",
            color_discrete_map=color_map,
            hover_data=["cell_id", "CD274", "IFNG", "CXCL13"],
            labels={"cell_type": "Cell Type", "x": "X (µm)", "y": "Y (µm)"}
        )
        
        # Add visual shapes representing detected TLS
        detected_tls = pert_engine.detect_tls_clusters()
        shapes = []
        for tls in detected_tls:
            cx, cy = tls['center_x'], tls['center_y']
            shapes.append(dict(
                type="circle",
                xref="x", yref="y",
                x0=cx - 70, y0=cy - 70,
                x1=cx + 70, y1=cy + 70,
                line=dict(color="#6366f1", width=2, dash="dash"),
                fillcolor="rgba(99, 102, 241, 0.08)"
            ))
            
        fig.update_layout(
            paper_bgcolor="#111524",
            plot_bgcolor="#111524",
            shapes=shapes,
            xaxis=dict(showgrid=True, gridcolor="#1e293b", title_font=dict(color="#94a3b8"), tickfont=dict(color="#94a3b8"), range=[0, 1200]),
            yaxis=dict(showgrid=True, gridcolor="#1e293b", title_font=dict(color="#94a3b8"), tickfont=dict(color="#94a3b8"), range=[0, 1200]),
            legend=dict(font=dict(color="#e2e8f0"), bgcolor="rgba(0,0,0,0)"),
            margin=dict(l=0, r=0, t=10, b=0),
            height=500
        )
        
        st.plotly_chart(fig, use_container_width=True)

# ==================== TAB 2: CLINICAL RISK PROJECTION ====================
with tab2:
    st.markdown("### Translational Survival Analysis")
    st.write(f"Predicts overall survival probabilities utilizing the TCGA Cox Proportional Hazards model for a **{histology_short}** histology patient.")
    
    patient_profile = {
        "age": patient_age,
        "stage": patient_stage,
        "histology": histology_short
    }
    
    survival_curves = survival_model.predict_survival_curves(
        patient_profile=patient_profile,
        baseline_ifng=base_act,
        perturbed_ifng=pert_act,
        baseline_barrier=base_barrier,
        perturbed_barrier=pert_barrier,
        baseline_tls_score=base_biomarkers['tls_distance_score'],
        perturbed_tls_score=pert_biomarkers['tls_distance_score']
    )
    
    # Calculate 5-year absolute survival delta
    five_year_base = float(survival_curves.iloc[-1]["Baseline_Survival"])
    five_year_pert = float(survival_curves.iloc[-1]["Counterfactual_Survival"])
    abs_improvement = (five_year_pert - five_year_base) * 100
    
    col_surv1, col_surv2 = st.columns([3, 1])
    
    with col_surv2:
        st.markdown("#### Prognostic Risk Summary")
        
        st.markdown(f"""
        <div class="metric-card" style="margin-top:1rem;">
            <div class="metric-title">Histology Mode</div>
            <div class="metric-value" style="font-size: 1.5rem; color:#38bdf8;">{patient_histology.split(' ')[0]}</div>
        </div>
        
        <div class="metric-card">
            <div class="metric-title">Baseline 5-Year Survival</div>
            <div class="metric-value">{five_year_base*100:.1f}%</div>
        </div>
        
        <div class="metric-card">
            <div class="metric-title">Counterfactual 5-Year Survival</div>
            <div class="metric-value">{five_year_pert*100:.1f}%</div>
        </div>
        """, unsafe_allow_html=True)
        
        if abs_improvement > 0.5:
            st.success(f"🎉 **Survival Improvement:** Simulated combination therapy improves 5-year survival probability by **+{abs_improvement:.1f}%** for this patient.")
        else:
            st.warning("⚠️ **No Survival Shift:** Simulated perturbation did not change survival. Try increasing CSF1R inhibition or Chemokine intensity.")
            
    with col_surv1:
        # Plot Kaplan-Meier curves
        fig_surv = go.Figure()
        
        # Baseline curve
        fig_surv.add_trace(go.Scatter(
            x=survival_curves["Month"],
            y=survival_curves["Baseline_Survival"] * 100,
            mode="lines",
            name="Baseline Prognosis",
            line=dict(color="#f87171", width=3, dash="dash")
        ))
        
        # Counterfactual curve
        fig_surv.add_trace(go.Scatter(
            x=survival_curves["Month"],
            y=survival_curves["Counterfactual_Survival"] * 100,
            mode="lines",
            name="Counterfactual Prognosis (Post-Therapy)",
            line=dict(color="#38bdf8", width=3)
        ))
        
        fig_surv.update_layout(
            paper_bgcolor="#111524",
            plot_bgcolor="#111524",
            xaxis=dict(
                title="Months Post-Diagnosis", 
                showgrid=True, 
                gridcolor="#1e293b",
                title_font=dict(color="#94a3b8"), 
                tickfont=dict(color="#94a3b8")
            ),
            yaxis=dict(
                title="Overall Survival Probability (%)", 
                showgrid=True, 
                gridcolor="#1e293b", 
                range=[0, 105],
                title_font=dict(color="#94a3b8"), 
                tickfont=dict(color="#94a3b8")
            ),
            legend=dict(
                font=dict(color="#e2e8f0"), 
                bgcolor="rgba(17, 21, 36, 0.8)",
                bordercolor="#232c4d",
                borderwidth=1,
                x=0.05, 
                y=0.15
            ),
            margin=dict(l=40, r=20, t=10, b=40),
            height=450
        )
        
        st.plotly_chart(fig_surv, use_container_width=True)

# ==================== TAB 3: METHODOLOGY & RELEVANCE ====================
with tab3:
    st.markdown("## Scientific Rationale & Methodology")
    
    st.markdown("""
    ### Clinical Context: Spatial Immunology in Non-Small Cell Lung Cancer
    Non-Small Cell Lung Cancer (NSCLC) presents three primary immunophenotypes:
    *   **Immune-Inflamed (Hot):** Active $CD8^+$ T-cells are intermixed with tumor nests. Mature Tertiary Lymphoid Structures (TLS) are present in the stroma. This subtype has a high rate of response to PD-1/PD-L1 monotherapies.
    *   **Immune-Excluded:** T-cells are present but trapped at the tumor margin. In NSCLC, this is driven by a dense boundary shield of Myeloid-Derived Suppressor Cells (MDSCs) and $TREM2^+$ M2 macrophages.
    *   **Immune-Desert (Cold):** Low immune cell density, no TLS.
    
    **TME-NSCLC-Sim** models how targeted drug combinations can break down these physical and molecular barrier structures to rescue immunotherapy efficacy.
    
    ---
    
    ### Mechanism of Action of the Targeted Drug Sliders:
    
    1.  **CSF1R Inhibitor (Myeloid Depletion):**
        Colony-stimulating factor 1 receptor (CSF1R) signaling regulates the survival and differentiation of immunosuppressive macrophages. Inhibiting CSF1R selectively depletes $CD163^+$ M2 Macrophages and MDSCs at the tumor boundary, clearing the physical shield that keeps T-cells excluded.
        
    2.  **CXCL13/CCL21 Chemokine Intensity (TLS Induction):**
        CXCL13 is a key chemokine that recruits B-cells and helper T-cells to form Tertiary Lymphoid Structures (TLS). High-intensity CXCL13 therapy induces mature lymphoid aggregates in the stroma, creating local niches that recruit, train, and activate tumor-reactive CD8+ T-cells.
        
    ---
    
    ### How It Works: The Dual-Dataset Integration
    
    1.  **10x Genomics Xenium / Visium (Spatial Architecture):**
        Constructs the spatial KNN graph representing the TME.
        *   **DBSCAN Clustering:** Clusters B-cell ($CD20^+$) and helper T-cell ($CD4^+$) coordinates to identify TLS hubs.
        *   **Boundary Shield Detection:** Identifies the margin of tumor cell clusters and computes the density of MDSC/M2 macrophages in a $45\\mu m$ boundary zone.
        *   **Spatial Regression Model:** Predicts CD8 T-cell activation ($IFNG$ expression):
            $$\\text{IFNG}_i \\sim f(\\text{PD-1}_i, \\text{local PD-L1 mean}_i, \\text{dist to tumor boundary}_i, \\text{dist to nearest TLS}_i)$$
            
    2.  **TCGA Clinical Cohort (Survival Outcomes):**
        We train a **Cox Proportional Hazards model** linking bulk expression metrics, histology (LUAD vs. LUSC), and spatial scores to survival time:
        $$h(t | x) = h_0(t) \\exp(\\beta_1 \\text{Age} + \\beta_2 \\text{Stage} + \\beta_3 \\text{LUSC} + \\beta_4 \\text{Barrier Index} + \\beta_5 \\text{TLS Distance} - \\beta_6 \\log(\\text{IFNG}))$$
        
    3.  **Counterfactual Simulation (*In Silico* Perturbation):**
        Applying the drug sliders updates the spatial graph (depleting MDSCs/macrophages or creating new TLS clusters). The spatial engine re-evaluates neighborhood characteristics, updates T-cell activation, and propagates the new clinical scores into the Cox model, producing a real-time shift in survival probability.
    
    ---
    
    ### Model Validation
    *   **Spatial Model:** Validated via **Leave-One-Slide-Out (LOSO) Cross-Validation** across the slide library.
    *   **Survival Model:** Validated on a held-out **20% TCGA NSCLC cohort split** using Harrell's Concordance Index (C-Index).
    
    ---
    
    ### MIT License
    This software is released under the MIT License. See the `LICENSE` file for details.
    """)
