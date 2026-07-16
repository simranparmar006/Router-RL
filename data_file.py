import pandas as pd
from datasets import load_dataset

def load_and_merge_data():
    features_df = load_dataset( "JiaqiXue/mmr-routing-20k", data_files="data/features/qwen06b_20k.jsonl")["train"].to_pandas()

    qwen06b_df = load_dataset( "JiaqiXue/mmr-routing-20k", data_files="data/qwen3-0.6b/judge_scores.jsonl")["train"].to_pandas()

    ministral8b_df = load_dataset( "JiaqiXue/mmr-routing-20k", data_files="data/ministral-8b/judge_scores.jsonl")["train"].to_pandas()

    qwen30ba3b_df = load_dataset("JiaqiXue/mmr-routing-20k", data_files="data/qwen3-30b-a3b/judge_scores.jsonl" )["train"].to_pandas()

    qwen30b_instruct_df = load_dataset("JiaqiXue/mmr-routing-20k", data_files="data/qwen3-30b-a3b-instruct/judge_scores.jsonl")["train"].to_pandas()


    qwen06b_df = qwen06b_df.rename(columns={"score": "qwen06b_score"})
    ministral8b_df = ministral8b_df.rename(columns={"score": "ministral8b_score"})
    qwen30ba3b_df = qwen30ba3b_df.rename(columns={"score": "qwen30ba3b_score"})
    qwen30b_instruct_df = qwen30b_instruct_df.rename(columns={"score": "qwen30b_instruct_score"})

    merged = features_df[["conversation_hash", "turn_idx", "difficulty"]]

    score_tables = [qwen06b_df, ministral8b_df, qwen30ba3b_df, qwen30b_instruct_df]
    score_columns = ["qwen06b_score", "ministral8b_score", "qwen30ba3b_score", "qwen30b_instruct_score"]

    for table, col in zip(score_tables, score_columns):
        merged = merged.merge(
            table[["conversation_hash", "turn_idx", col]],
            on=["conversation_hash", "turn_idx"],
            how="inner"
        )

    return merged