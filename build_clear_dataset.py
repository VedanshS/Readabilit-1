import os
import pandas as pd
from datasets import load_dataset

DATA_DIR = "./training_texts/"
CSV_PATH = "readability_labels.csv"

def download_and_format_clear_corpus():
    print("Fetching the CLEAR Corpus from Hugging Face...")
    os.makedirs(DATA_DIR, exist_ok=True)
    
    # Load the official dataset
    try:
        dataset = load_dataset("casey-martin/CommonLit-Ease-of-Readability", split="train")
        df = pd.DataFrame(dataset)
    except Exception as e:
        print(f"Failed to download dataset. Check your internet connection. Error: {e}")
        return

    # Handle column naming variations in the dataset
    text_col = 'Excerpt' if 'Excerpt' in df.columns else 'excerpt'
    score_col = 'BT_easiness' if 'BT_easiness' in df.columns else 'target'
    
    records = []
    
    print(f"Dataset loaded! Extracting {len(df)} human-graded texts...")
    for index, row in df.iterrows():
        # Clean text
        text = str(row[text_col]).strip()
        target_score = float(row[score_col])
        
        # Save as individual text file
        filename = f"clear_text_{index}.txt"
        filepath = os.path.join(DATA_DIR, filename)
        
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(text)
            
        records.append({"filename": filename, "target_score": target_score})
        
    # Save the master CSV
    final_df = pd.DataFrame(records)
    final_df.to_csv(CSV_PATH, index=False)
    print(f"SUCCESS! Downloaded {len(records)} texts to {DATA_DIR} and created {CSV_PATH}.")

if __name__ == "__main__":
    download_and_format_clear_corpus()