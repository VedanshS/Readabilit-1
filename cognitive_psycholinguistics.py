import os
import pandas as pd
import spacy
from datasets import load_dataset
import urllib.request

nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])

class RealPsycholinguistics:
    def __init__(self):
        print("Loading Academic Psycholinguistic Databases (This takes a moment)...")
        self.aoa_dict = {}
        self.conc_dict = {}
        self._load_kuperman_aoa()
        self._load_brysbaert_concreteness()

    def _load_kuperman_aoa(self):
        """Loads the real Kuperman et al. 2012 Age of Acquisition dataset (50k+ words)"""
        try:
            dataset = load_dataset("StephanAkkerman/English-Age-of-Acquisition", split="train")
            df = dataset.to_pandas()
            # Map words to their Mean Age of Acquisition
            self.aoa_dict = dict(zip(df['Word'].astype(str).str.lower(), df['Rating.Mean']))
            print(f"Loaded {len(self.aoa_dict)} words from Kuperman AoA Database.")
        except Exception as e:
            print(f"Failed to load AoA from HuggingFace: {e}")

    def _load_brysbaert_concreteness(self):
        """Loads the real Brysbaert et al. 2014 Concreteness dataset (40k+ words)"""
        conc_file = "Brysbaert_Concreteness.csv"
        url = "https://raw.githubusercontent.com/rkk2000/concreteness/master/Concreteness_ratings_Brysbaert_et_al_BRM.txt"
        
        if not os.path.exists(conc_file):
            try:
                urllib.request.urlretrieve(url, conc_file)
            except Exception as e:
                print(f"Could not download Concreteness dataset: {e}")
                return

        try:
            df = pd.read_csv(conc_file, sep='\t')
            self.conc_dict = dict(zip(df['Word'].astype(str).str.lower(), df['Conc.M']))
            print(f"Loaded {len(self.conc_dict)} words from Brysbaert Concreteness Database.")
        except Exception as e:
            print(f"Error reading Concreteness file: {e}")

    def extract_cognitive_load(self, text: str):
        """Analyzes text against the 70,000+ word dictionaries."""
        doc = nlp(text)
        total_aoa, total_conc, valid_aoa, valid_conc = 0, 0, 0, 0
        
        for token in doc:
            if token.is_alpha and not token.is_stop:
                word = token.lemma_.lower()
                
                if word in self.aoa_dict:
                    total_aoa += self.aoa_dict[word]
                    valid_aoa += 1
                    
                if word in self.conc_dict:
                    total_conc += self.conc_dict[word]
                    valid_conc += 1
                    
        return {
            "avg_aoa": (total_aoa / valid_aoa) if valid_aoa > 0 else 5.0,
            "avg_concreteness": (total_conc / valid_conc) if valid_conc > 0 else 3.0,
            "hard_words_ratio": sum(1 for w in doc if w.lemma_.lower() in self.aoa_dict and self.aoa_dict[w.lemma_.lower()] > 12) / max(len(doc), 1)
        }

# Singleton instance so we don't load 70k words for every single text
psych_engine = RealPsycholinguistics()

def get_real_cognitive_load(text: str):
    return psych_engine.extract_cognitive_load(text)