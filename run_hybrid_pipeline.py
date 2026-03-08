import os
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from supreme_topology_engine import build_multiplex_topology
from cognitive_psycholinguistics import get_real_cognitive_load
from neuro_symbolic_solver import discover_formula

TEXT_DIR = "./training_texts/"
LABELS_CSV = "readability_labels.csv"
FINAL_FEATURES_CSV = "gutr_hybrid_features.csv"

def run_hybrid_research():
    print("--- Starting Phase 1: Feature Extraction ---")
    df_labels = pd.read_csv(LABELS_CSV)
    all_features = []
    
    # For speed during testing, we'll process the first 200 texts.
    # To run the full 5000+ texts for your actual paper, remove `.head(200)`
    for index, row in df_labels.head(200).iterrows():
        filename = row['filename']
        filepath = os.path.join(TEXT_DIR, filename)
        
        if os.path.exists(filepath):
            with open(filepath, 'r', encoding='utf-8') as f:
                text = f.read()
            
            try:
                topo_features = build_multiplex_topology(text)
                cog_features = get_real_cognitive_load(text)
                
                combined = {
                    "filename": filename,
                    "human_comprehension_score": row['target_score'],
                    **topo_features,
                    **cog_features
                }
                all_features.append(combined)
            except Exception as e:
                pass
                
    df_features = pd.DataFrame(all_features)
    
    print("\n--- Starting Phase 2: Unsupervised Pure Math (PCA) ---")
    # Isolate only the mathematical graph features (No human labels!)
    math_features = df_features[['graph_density', 'semantic_clustering', 'algebraic_connectivity', 'topological_loops']]
    
    scaler = StandardScaler()
    scaled_math = scaler.fit_transform(math_features)
    
    pca = PCA(n_components=1)
    pure_semantic_score = pca.fit_transform(scaled_math)
    
    # Add this pure mathematical axis to our dataset
    df_features['Pure_Semantic_Complexity'] = pure_semantic_score
    df_features.to_csv(FINAL_FEATURES_CSV, index=False)
    
    print("\n--- Starting Phase 3: Neuro-Symbolic Validation ---")
    # Validate our pure math against the human CLEAR corpus scores
    correlation = df_features['Pure_Semantic_Complexity'].corr(df_features['human_comprehension_score'])
    print(f"Pearson Correlation between Pure Topology and Human Comprehension: {correlation:.4f}")
    
    discover_formula(df_features)

if __name__ == "__main__":
    run_hybrid_research()