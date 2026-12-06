import pandas as pd
import os 
from dotenv import load_dotenv

from src import ExperimentConfig, PromptStrategies, Twin2KDataset, LLMProvider, CloseModelSelection
from src.fewshot_ablation import FewShotAblation, FewShotAblationConfig

load_dotenv()

model_name = CloseModelSelection.gpt6_luna.value
kate_models = None
config = ExperimentConfig(
    n_twins=30,
    n_units=35, # need to be <= 40 
    output_dir="./exports"
)
provider = LLMProvider(
    provider="openai",
    model_name=model_name,
    token=os.getenv("OPENAI_KEY"),
    max_new_tokens=4096,
    temperature=1,
    load_in_4bit=False,
)

ablation = FewShotAblationConfig(
    shot_counts=(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 15, 20, 25, 30),
    # shot_counts=(1, 2, 3, 4, 5),
    property_shots=10,
    properties=(
        "fewshot_self",
        "random_labels",
        "other_persona",
        "synthetic",
        "synthetic_person_labels",
    ),
    kate_model=None,
    synthetic_path="./data/synthetic_shots.xlsx",
)

dataset = Twin2KDataset(config)
dataset.load()
dataset.select_test_set()
experiment = FewShotAblation(
    config,
    dataset,
    PromptStrategies(config),
    provider,
    ablation,
)

print(
    f"{len(experiment.conditions)} conditions x {len(dataset.test_items)} items "
    f"= {experiment.n_calls_planned()} calls"
)
experiment.run(parallel=True)
experiment.evaluate()


with pd.option_context("display.width", 220, "display.precision", 3):
    print(experiment.main_results)
    print(experiment.property_effects)
print("Saved to", experiment.save())
