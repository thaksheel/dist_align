import os

import pandas as pd
from dotenv import load_dotenv

from src import ExperimentConfig, MultiSeedEvaluation, Twin2KDataset
from src.llm_provider import LLMProvider


def main():
    load_dotenv()
    config = ExperimentConfig(
        n_twins=20,
        n_units=10,
        strategies=("direct", "verbalized", "population", "fewshot_self"),
        seeds=tuple(range(10)),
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
    evaluation = MultiSeedEvaluation(config, dataset, provider)
    print(f"Planned LLM calls: {evaluation.n_calls_planned()}")
    evaluation.run(parallel=True)

    with pd.option_context("display.width", 220, "display.max_columns", 30):
        print(evaluation.formatted("metrics"))
    print("Saved to", evaluation.save())


if __name__ == "__main__":
    main()
