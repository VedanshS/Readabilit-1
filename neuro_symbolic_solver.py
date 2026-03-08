import pandas as pd
from gplearn.genetic import SymbolicRegressor
from sklearn.model_selection import train_test_split
import joblib

def discover_formula(df):
    print("\nInitiating Neuro-Symbolic Equation Discovery...")
    
    features = ['graph_density', 'semantic_clustering', 'algebraic_connectivity', 
                'topological_loops', 'avg_aoa', 'avg_concreteness', 'Pure_Semantic_Complexity']
    
    X = df[features]
    y = df['human_comprehension_score'] 

    # The AI builds a literal math equation using these operators
    function_set = ['add', 'sub', 'mul', 'div', 'sqrt', 'abs']

    est_gp = SymbolicRegressor(
        population_size=2000, 
        generations=20,        
        function_set=function_set,
        stopping_criteria=0.01,
        p_crossover=0.7, 
        p_subtree_mutation=0.1,
        parsimony_coefficient=0.01, # Forces elegance/simplicity
        random_state=42,
        verbose=1
    )

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    est_gp.fit(X_train, y_train)

    print("\n" + "="*80)
    print(" UNIVERSAL LAW OF READABILITY DISCOVERED ")
    print("="*80)
    print(f"Mathematical Formula: \nReadability = {est_gp._program}")
    print(f"\nAccuracy (R^2) on unseen human data: {est_gp.score(X_test, y_test):.4f}")
    print("="*80)
    
    joblib.dump(est_gp, "supreme_readability_law.pkl")