"""
Execution Orchestrator for the Redrob Intelligent Candidate Discovery Pipeline.
"""

import os
import argparse
import pandas as pd
from src.load_data import StreamDataLoader
from src.preprocess import CandidatePreprocessor
from src.embeddings import VectorEmbeddingEngine
from src.ranker import CandidateRanker

def execute_pipeline(data_path: str, output_path: str, limit: int = -1):
    print("="*70)
    print("STARTING INTELLECTUAL HYBRID CANDIDATE DISCOVERY & RANKING SYSTEMS ENGINE")
    print("="*70)

    # Core target context derived from job_description.docx parameters
    target_job_description = (
        "Senior AI Engineer Founding Team Redrob AI Series A AI-native talent intelligence platform Pune Noida India. "
        "5-9 years experience. Deep technical depth in modern ML systems: embeddings, retrieval, ranking, LLMs, fine-tuning, "
        "RAG, vector infrastructure. Scrappy product-engineering attitude, building initial systems from scratch, infrastructure deployment, "
        "system architecture ownership."
    )

    # 1. Load data from source
    loader = StreamDataLoader(data_path)
    raw_records = loader.load(limit=limit)
    print(f"[Stage 1] Successfully loaded {len(raw_records)} source records from disk.")

    # 2. Extract and flatten features
    preprocessor = CandidatePreprocessor()
    df_processed = preprocessor.pipeline(raw_records)
    print(f"[Stage 2] Structural feature extraction completed across flat dataframe shapes: {df_processed.shape}")

    # 3. Vectorize text corpus arrays
    embedding_unit = VectorEmbeddingEngine(model_name='BAAI/bge-large-en-v1.5')
    print("[Stage 3] Vectorizing candidate historical corporate text matrices...")
    candidate_embeddings = embedding_unit.encode_text_corpus(df_processed['search_corpus'].tolist())
    jd_embedding = embedding_unit.encode_job_description(target_job_description)
    print(f"[Stage 3] Text vectors generated successfully. Candidate matrix signature: {candidate_embeddings.shape}")

    # 4. Score and rank candidates
    ranker = CandidateRanker()
    final_top_100 = ranker.rank_candidates(df_processed, candidate_embeddings, jd_embedding)
    
    # 5. Export formatted recommendations
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    final_top_100.to_csv(output_path, index=False)
    print("="*70)
    print(f"PIPELINE COMPLETE. Top 100 choices exported to: {output_path}")
    print("="*70)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Redrob Candidate Discovery Ranking System CLI Engine.")
    parser.add_argument('--data', type=str, default='data/sample_candidates.json', help='Path to source data')
    parser.add_argument('--output', type=str, default='output/submission.csv', help='Target output file path location')
    parser.add_argument('--limit', type=str, default='-1', help='Memory testing limit configuration')
    
    args = parser.parse_args()
    execute_pipeline(args.data, args.output, limit=int(args.limit))
