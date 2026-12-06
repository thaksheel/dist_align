import os

import pandas as pd
from dotenv import load_dotenv

from src import ExperimentConfig, FewShotAblationConfig, MultiSeedEvaluation, Twin2KDataset
from src.llm_provider import LLMProvider


def main():
    load_dotenv()
    config = ExperimentConfig(
        n_twins=20,
        n_units=10,
        seeds=tuple(range(10)),
    )
    ablation = FewShotAblationConfig(
        shot_counts=(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 15, 20, 25, 30),
        property_shots=10,
        properties=("fewshot_self", "random_labels", "flipped_labels", "other_persona",
                    "nearest_persona", "synthetic", "synthetic_person_labels"),
        crowd_shot_counts=(1, 2, 5, 10, 15, 20, 30, 40, 50),
        crowd_mode="many_people",
        synthetic_path="./data/synthetic_shots.xlsx",
    )
    provider = LLMProvider(
        provider="openai",
        model_name="gpt-6-luna",
        token=os.getenv("OPENAI_KEY"),
        temperature=1,
        load_in_4bit=False,
    )

    dataset = Twin2KDataset(config)
    dataset.load()
    evaluation = MultiSeedEvaluation(config, dataset, provider, ablation)
    print(f"Planned LLM calls: {evaluation.n_calls_planned()}")
    evaluation.run(parallel=True)

    with pd.option_context("display.width", 220, "display.max_columns", 30):
        print(evaluation.formatted("main_results"))
        print(evaluation.formatted("crowd_match"))
    print("Saved to", evaluation.save())


if __name__ == "__main__":
    main()
