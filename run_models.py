import os

import pandas as pd
from dotenv import load_dotenv

from src import ExperimentConfig, ModelComparison, Twin2KDataset
from src.llm_provider import LLMProvider

MODELS = {
    "GPT-4.1": "gpt-4.1",
    "GPT-5.4": "gpt-5.4",
    "GPT-6": "gpt-6-luna",
}


def main():
    load_dotenv()
    config = ExperimentConfig(
        n_twins=20,
        n_units=10,
        strategies=("direct", "verbalized", "population", "fewshot_self"),
        seeds=tuple(range(10)),
    )
    providers = {
        label: LLMProvider(
            provider="openai",
            model_name=model_name,
            token=os.getenv("OPENAI_KEY"),
            temperature=1,
            load_in_4bit=False,
            reasoning_effort="low",
        )
        for label, model_name in MODELS.items()
    }

    dataset = Twin2KDataset(config)
    dataset.load()
    comparison = ModelComparison(config, dataset, providers)
    comparison.run(parallel=True)

    with pd.option_context("display.width", 220, "display.max_columns", 30):
        for metric in ("mean_JSD", "het_wasserstein", "het_sd_ratio", "mean_MAE"):
            print(f"\n{metric}")
            print(comparison.by_metric(metric))
    print("Saved to", comparison.save())


if __name__ == "__main__":
    main()
