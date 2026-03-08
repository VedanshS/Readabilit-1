import networkx as nx
import numpy as np
import spacy
import torch
from sentence_transformers import SentenceTransformer, util
from gtda.homology import VietorisRipsPersistence

# Highly accurate transformer models
nlp = spacy.load("en_core_web_trf", disable=["ner"]) # TRF is much more accurate than SM
embedder = SentenceTransformer('all-mpnet-base-v2')

# Use GPU if available (Highly recommended for books)
device = 'cuda' if torch.cuda.is_available() else 'cpu'
embedder = embedder.to(device)

def chunk_text(text: str, max_words=500, overlap=50):
    """Safely chunks a whole book into manageable overlapping segments."""
    words = text.split()
    for i in range(0, len(words), max_words - overlap):
        yield " ".join(words[i:i + max_words])

# def build_multiplex_topology(text: str):
#     """Builds a memory-safe, massive-scale semantic graph from a whole book."""
#     G = nx.Graph()
#     valid_concepts = set()
    
#     # 1. PARSE SYNTAX IN CHUNKS (Memory Safe)
#     for chunk in chunk_text(text):
#         doc = nlp(chunk)
#         for sent in doc.sents:
#             chunks = [c.lemma_.lower() for c in sent.noun_chunks if len(c.text) > 2 and not c.root.is_stop]
#             valid_concepts.update(chunks)
            
#             # Syntax adjacency
#             for i in range(len(chunks) - 1):
#                 if G.has_edge(chunks[i], chunks[i+1]):
#                     G[chunks[i]][chunks[i+1]]['weight'] += 0.5
#                 else:
#                     G.add_edge(chunks[i], chunks[i+1], weight=0.5)

#     unique_concepts = list(valid_concepts)
    
#     # 2. BATCHED TENSOR EMBEDDINGS (Prevents GPU/RAM OOM)
#     if len(unique_concepts) > 5:
#         # Batch encode concepts to handle vocabularies of 10,000+ words
#         batch_size = 256
#         embeddings = []
#         for i in range(0, len(unique_concepts), batch_size):
#             batch = unique_concepts[i:i+batch_size]
#             emb = embedder.encode(batch, convert_to_tensor=True, device=device)
#             embeddings.append(emb)
#         embeddings = torch.cat(embeddings, dim=0)
        
#         # Calculate cosine similarity (Cosine Distance)
#         sim_matrix = util.cos_sim(embeddings, embeddings).cpu().numpy()
        
#         # Free GPU memory
#         del embeddings
#         if device == 'cuda': torch.cuda.empty_cache()

#         # Add deep semantic edges
#         high_sim_indices = np.where(sim_matrix > 0.75)
#         for idx1, idx2 in zip(high_sim_indices[0], high_sim_indices[1]):
#             if idx1 < idx2: 
#                 c1, c2 = unique_concepts[idx1], unique_concepts[idx2]
#                 weight = float(sim_matrix[idx1][idx2])
#                 if G.has_edge(c1, c2):
#                     G[c1][c2]['weight'] += weight
#                 else:
#                     G.add_edge(c1, c2, weight=weight)

#     # 3. ADVANCED NETWORK METRICS
#     try:
#         # Use largest connected component to avoid infinity errors
#         components = list(nx.connected_components(G))
#         if components:
#             largest_cc = G.subgraph(max(components, key=len))
#             diameter = nx.diameter(largest_cc)
#             avg_path = nx.average_shortest_path_length(largest_cc)
#         else:
#             diameter, avg_path = 0, 0
            
#         clustering = nx.average_clustering(G, weight='weight')
        
#         # Eigenvector centrality measures the influence of core themes
#         eigen_centrality = np.mean(list(nx.eigenvector_centrality_numpy(G, weight='weight').values()))
#     except Exception:
#         diameter, avg_path, clustering, eigen_centrality = 0, 0, 0, 0

#     # 4. TRUE TOPOLOGICAL DATA ANALYSIS (TDA)
#     try:
#         if len(unique_concepts) > 5:
#             # Create a distance matrix (1 - similarity)
#             distance_matrix = 1.0 - sim_matrix
#             np.fill_diagonal(distance_matrix, 0)
            
#             # Extract 0D (components) and 1D (loops/tangents) Betti numbers
#             VR = VietorisRipsPersistence(metric="precomputed", homology_dimensions=[0, 1])
#             persistence_diagrams = VR.fit_transform([distance_matrix])
            
#             diagram = persistence_diagrams[0]
#             lifespans = diagram[:, 1] - diagram[:, 0]
            
#             # Sum of lifespans of 1D topological holes (How convoluted the narrative is)
#             betti_1_complexity = np.sum(lifespans[diagram[:, 2] == 1]) 
#         else:
#             betti_1_complexity = 0.0
#     except Exception as e:
#         print(f"TDA Error: {e}")
#         betti_1_complexity = 0.0

#     return {
#         "network_diameter": diameter,
#         "avg_semantic_path": avg_path,
#         "semantic_clustering": clustering,
#         "eigenvector_centrality_mean": eigen_centrality,
#         "betti_1_topological_loops": betti_1_complexity,
#         "total_unique_concepts": len(unique_concepts)
#     }

def build_multiplex_topology(text: str):
    """Memory-Safe Multiplex Graph for 16GB RAM / 4GB VRAM Laptops"""
    G = nx.Graph()
    valid_concepts = set()
    
    # 1. PARSE SYNTAX IN CHUNKS
    for chunk in chunk_text(text, max_words=300, overlap=30): # Smaller chunks for CPU
        doc = nlp(chunk)
        for sent in doc.sents:
            chunks = [c.lemma_.lower() for c in sent.noun_chunks if len(c.text) > 2 and not c.root.is_stop]
            valid_concepts.update(chunks)
            
            for i in range(len(chunks) - 1):
                if G.has_edge(chunks[i], chunks[i+1]):
                    G[chunks[i]][chunks[i+1]]['weight'] += 0.5
                else:
                    G.add_edge(chunks[i], chunks[i+1], weight=0.5)

    unique_concepts = list(valid_concepts)
    
    # ==========================================
    # HARDWARE SAFETY LIMIT 1: RAM PROTECTION
    # ==========================================
    # Giotto-TDA will crash 16GB RAM if concepts exceed ~1500. 
    # We take the top 1500 most important concepts based on graph degree.
    if len(unique_concepts) > 1500:
        concept_degrees = dict(G.degree())
        unique_concepts = sorted(unique_concepts, key=lambda x: concept_degrees.get(x, 0), reverse=True)[:1500]

    # 2. BATCHED TENSOR EMBEDDINGS
    if len(unique_concepts) > 5:
        # ==========================================
        # HARDWARE SAFETY LIMIT 2: VRAM PROTECTION
        # ==========================================
        batch_size = 32 # DOWN FROM 256! This prevents the RTX 3050 4GB VRAM crash.
        embeddings = []
        for i in range(0, len(unique_concepts), batch_size):
            batch = unique_concepts[i:i+batch_size]
            with torch.no_grad(): # Tells GPU not to store gradients (Saves massive VRAM)
                emb = embedder.encode(batch, convert_to_tensor=True, device=device)
                embeddings.append(emb)
        embeddings = torch.cat(embeddings, dim=0)
        
        sim_matrix = util.cos_sim(embeddings, embeddings).cpu().numpy()
        
        # Aggressive GPU Memory cleanup
        del embeddings
        if device == 'cuda': 
            torch.cuda.empty_cache()

        high_sim_indices = np.where(sim_matrix > 0.75)
        for idx1, idx2 in zip(high_sim_indices[0], high_sim_indices[1]):
            if idx1 < idx2: 
                c1, c2 = unique_concepts[idx1], unique_concepts[idx2]
                weight = float(sim_matrix[idx1][idx2])
                if G.has_edge(c1, c2):
                    G[c1][c2]['weight'] += weight
                else:
                    G.add_edge(c1, c2, weight=weight)

    # 3. ADVANCED NETWORK METRICS
    try:
        components = list(nx.connected_components(G))
        if components:
            largest_cc = G.subgraph(max(components, key=len))
            diameter = nx.diameter(largest_cc)
            avg_path = nx.average_shortest_path_length(largest_cc)
        else:
            diameter, avg_path = 0, 0
            
        clustering = nx.average_clustering(G, weight='weight')
        eigen_centrality = np.mean(list(nx.eigenvector_centrality_numpy(G, weight='weight').values()))
    except Exception:
        diameter, avg_path, clustering, eigen_centrality = 0, 0, 0, 0

    # 4. TRUE TOPOLOGICAL DATA ANALYSIS (TDA)
    try:
        if len(unique_concepts) > 5:
            distance_matrix = 1.0 - sim_matrix
            np.fill_diagonal(distance_matrix, 0)
            
            VR = VietorisRipsPersistence(metric="precomputed", homology_dimensions=[0, 1])
            persistence_diagrams = VR.fit_transform([distance_matrix])
            
            diagram = persistence_diagrams[0]
            lifespans = diagram[:, 1] - diagram[:, 0]
            betti_1_complexity = np.sum(lifespans[diagram[:, 2] == 1]) 
        else:
            betti_1_complexity = 0.0
    except Exception as e:
        betti_1_complexity = 0.0

    return {
        "network_diameter": diameter,
        "avg_semantic_path": avg_path,
        "semantic_clustering": clustering,
        "eigenvector_centrality_mean": eigen_centrality,
        "betti_1_topological_loops": betti_1_complexity,
        "total_unique_concepts": len(unique_concepts) # Note: Will cap at 1500
    }