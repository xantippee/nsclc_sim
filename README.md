# TME-NSCLC-Sim: NSCLC Spatial Simulator

TME-NSCLC-Sim is an interactive **Digital Twin** and **Counterfactual Simulation Engine** designed to model the Tertiary Lymphoid Structure (TLS) architecture and Myeloid Barriers in the Non-Small Cell Lung Cancer (NSCLC) tumor microenvironment. 

By integrating **spatial multi-channel transcriptomics coordinates** with **large-scale patient clinical survival cohorts (TCGA LUAD/LUSC)**, TME-NSCLC-Sim projects how targeted drug therapies affect patient-level 5-year survival probability.

---

## 🔬 Clinical Relevance: Tertiary Lymphoid Structures & Myeloid Barriers

In Non-Small Cell Lung Cancer (NSCLC), standard immunotherapies (like pembrolizumab monotherapy) are approved for patients with high tumor PD-L1 expression (TPS $\ge 50\%$). However, over 50% of these patients do not respond to therapy due to spatial microenvironment structures:
1.  **The Myeloid Barrier:** Immunosuppressive cells, such as Myeloid-Derived Suppressor Cells (MDSCs) and $TREM2^+$ M2 macrophages, form a physical "shield" along the stroma-tumor boundary. This shield physically excludes cytotoxic CD8+ T-cells, trapping them in the stroma.
2.  **Tertiary Lymphoid Structures (TLS):** These are organized aggregates of B-cells ($CD20^+$) and helper T-cells ($CD4^+$) that form in the stroma near the tumor nests. TLS function as "local training camps" that activate and recruit cytotoxic T-cells. The proximity and maturation of TLS are key predictors of patient response and survival.

**TME-NSCLC-Sim** simulates targeted drug combinations—**CSF1R Inhibitors** (myeloid depletion) and **Chemokine Therapy** (TLS induction)—to model how cold or excluded TME configurations can be transformed to restore immunotherapy response.

---

## 🧬 Digital Twin & Counterfactual Modeling

TME-NSCLC-Sim operates on a dual-modality machine learning pipeline:

```
[Spatial Slide (Xenium/CODEX)] ➔ [DBSCAN TLS Clustering & Boundary Detection]
                                                     │
                                                     ▼
[Cox Survival Model (TCGA)] 🞀───────── [Spatial Biomarker Index]
            │
            ▼
[5-Year Patient Survival Curve (LUAD/LUSC)]
```

1.  **The Digital Twin (Spatial Graph):** 
    Using spatial coordinates, TME-NSCLC-Sim builds a physical cell interaction graph.
    *   **DBSCAN Clustering:** Performs density clustering on B-cell ($CD20^+$) and helper T-cell ($CD4^+$) coordinates to identify mature lymphoid aggregates (TLS clusters).
    *   **Boundary Detection:** Detects the outer margins of tumor cell nests and calculates the density of MDSC/M2 macrophages in a $45\mu m$ boundary zone (Myeloid Barrier Index).
    *   **Spatial Regression Model:** Predicts CD8 T-cell activation ($IFNG$ expression) based on higher-order spatial features:
        $$\text{IFNG}_i \sim f(\text{PD-1}_i, \text{local PD-L1 mean}_i, \text{dist to tumor boundary}_i, \text{dist to nearest TLS}_i)$$

2.  **The Counterfactual Model (Targeted Drug Sliders):**
    By sliding therapeutic controls on the dashboard, users can simulate targeted interventions *in silico*:
    *   **CSF1R Inhibitor (Myeloid Depletion):** Selectively depletes MDSCs and M2 Macrophages at the tumor boundary, clearing the boundary shield.
    *   **CXCL13 / CCL21 Chemokine Intensity:** Stimulates local chemokine recruiting. An intensity $\ge 2.0$ virtually injects a mature TLS cluster in the stroma, decreasing the tumor-to-TLS distance.
    
    The spatial engine re-evaluates the cell graph and predicts the counterfactual CD8+ T-cell activation state.

3.  **Survival Risk Translation (TCGA LUAD/LUSC):**
    We train a Cox Proportional Hazards model on a TCGA clinical cohort. It accounts for age, clinical stage, histology type (LUAD vs. LUSC), and spatial biomarkers (barrier index and TLS distance score). The updated spatial scores are propagated into this Cox model, producing a real-time shift in the patient's predicted overall survival curve.

---

## 📈 Model Validation Strategy

*   **Spatial Model (Slide-Level Cross-Validation):** The spatial engine uses **Leave-One-Slide-Out (LOSO) Cross-Validation** across the tissue library to ensure spatial neighborhood rules generalize to new tissue layouts.
*   **Survival Model (Patient-Level Split):** The Cox model is trained and tested on an 80/20 train-test split of the TCGA cohort, evaluated using **Harrell's Concordance Index (C-Index)**.

---

## 💻 Installation & Setup

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/yourusername/NSCL.git
    cd NSCL
    ```

2.  **Initialize Virtual Environment (using uv):**
    Ensure `uv` is installed, then run:
    ```bash
    uv venv --python 3.10
    ```

3.  **Install dependencies:**
    ```bash
    uv pip install -r requirements.txt
    ```

4.  **Run the test suite:**
    Verify the spatial engines, TLS clustering, and Cox models are functioning:
    ```bash
    .venv\Scripts\python.exe -m unittest tests/test_nsclc.py
    ```

5.  **Launch the dashboard:**
    ```bash
    uv run streamlit run app.py
    ```
    Open the local address (typically `http://localhost:8501`) in your browser to interact with the NSCLC simulator.

---

## 📄 License
This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.
