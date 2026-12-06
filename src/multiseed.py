import json
import os
import time
from dataclasses import asdict, replace

import numpy as np
import pandas as pd

from .config import ExperimentConfig
from .dataset import Twin2KDataset
from .experiment import DistributionAlignmentExperiment
from .fewshot_ablation import FewShotAblation, FewShotAblationConfig
from .strategies import PromptStrategies

KEY_METRICS = ("mean_JSD", "het_wasserstein", "het_sd_ratio", "mean_MAE", "pattern_r",
               "indiv_agreement", "indiv_brier")


class MultiSeedEvaluation:
    """Repeats an experiment on a different test-set slice for each seed and
    reports the mean and standard deviation of every result.

    Parameters
    ----------
    config : ExperimentConfig
        Run settings; `config.seeds` lists the seeds (10 by default). Each seed
        draws its own twins and products for the test set.
    dataset : Twin2KDataset
        Loaded dataset (loaded once and reused for every seed).
    provider : LLMProvider
        LLM backend.
    ablation : FewShotAblationConfig, optional
        Run the few-shot ablation. Omit to run the prompting strategies.
    encoder : object, optional
        KATE encoder, built once from `ablation.kate_model` when omitted.

    Attributes
    ----------
    results : pandas.DataFrame
        Every LLM call from every seed, with a `seed` column.
    per_seed : dict of str to pandas.DataFrame
        Each summary table with one block per seed.
    mean, std, count : dict of str to pandas.DataFrame
        Each summary table averaged over seeds, its standard deviation, and the
        number of seeds with a value.
    test_sets : pandas.DataFrame
        The twin x product items of every seed.

    Methods
    -------
    n_calls_planned()
        LLM calls the run would make across all seeds (before caching).
    run(parallel=False)
        Run and evaluate every seed.
    formatted(name, digits=4)
        A summary table as "mean ± std" strings.
    save(tag=None)
        Write per-call results, per-seed tables, summaries and plots.
    """

    def __init__(self, config: ExperimentConfig, dataset: Twin2KDataset, provider,
                 ablation: FewShotAblationConfig | None = None, encoder=None):
        self.config = config
        self.dataset = dataset
        self.provider = provider
        self.ablation = ablation
        self.encoder = encoder
        if ablation is not None and "kate" in ablation.properties and encoder is None:
            self.encoder = FewShotAblation.build_encoder(ablation)
        self.results = self.test_sets = None
        self.per_seed, self.mean, self.std, self.count = {}, {}, {}, {}
        self.prompt_examples = {}

    @property
    def main_table(self) -> str:
        return "metrics" if self.ablation is None else "main_results"

    def make_experiment(self, config: ExperimentConfig):
        strategies = PromptStrategies(config)
        if self.ablation is None:
            return DistributionAlignmentExperiment(config, self.dataset, strategies,
                                                   self.provider)
        return FewShotAblation(config, self.dataset, strategies, self.provider, self.ablation,
                               self.encoder)

    def n_calls_planned(self) -> int:
        total = 0
        for seed in self.config.seeds:
            config = replace(self.config, seed=seed)
            self.dataset.config = config
            self.dataset.select_test_set()
            total += self.make_experiment(config).n_calls_planned()
        self.dataset.config = self.config
        return total

    def run(self, parallel: bool = False) -> pd.DataFrame:
        tables, results, test_sets = {}, [], []
        for seed in self.config.seeds:
            config = replace(self.config, seed=seed)
            self.dataset.config = config
            self.dataset.select_test_set()
            experiment = self.make_experiment(config)
            experiment.run(parallel=parallel)
            experiment.evaluate()
            for name, table in experiment.summary_tables().items():
                if not table.empty:
                    tables.setdefault(name, []).append(table.assign(seed=seed))
            results.append(experiment.results.assign(seed=seed))
            test_sets.append(experiment.test_items.assign(seed=seed))
            self.prompt_examples = self.prompt_examples or experiment.prompt_examples
        self.dataset.config = self.config
        self.results = pd.concat(results, ignore_index=True)
        self.test_sets = pd.concat(test_sets, ignore_index=True)
        for name, frames in tables.items():
            self.per_seed[name] = pd.concat(frames)
            self.mean[name], self.std[name], self.count[name] = self.aggregate(frames)
        return self.mean[self.main_table]

    @staticmethod
    def aggregate(frames: list) -> tuple:
        table = pd.concat(frames)
        levels = list(range(table.index.nlevels))
        numbers = table.select_dtypes("number").drop(columns="seed")
        labels = frames[0].select_dtypes(exclude="number")
        grouped = numbers.groupby(level=levels, sort=False)
        mean, std, count = grouped.mean(), grouped.std(), grouped.count()
        return labels.join(mean, how="right"), std, count

    def formatted(self, name: str, digits: int = 4) -> pd.DataFrame:
        mean, std = self.mean[name], self.std[name]
        cols = [c for c in std.columns if c in mean.columns]
        text = mean[cols].round(digits).astype(str) + " ± " + std[cols].round(digits).astype(str)
        return mean.drop(columns=cols).join(text)

    def save(self, tag: str | None = None) -> str:
        out = os.path.join(self.config.output_dir,
                           tag or time.strftime("multiseed_%Y%m%d_%H%M%S"))
        for sub in ("per_seed", "summary", "data", "plots"):
            os.makedirs(os.path.join(out, sub), exist_ok=True)
        self.results.to_csv(os.path.join(out, "per_call_results.csv"), index=False)
        self.test_sets.to_csv(os.path.join(out, "data", "test_sets.csv"), index=False)
        for name in self.per_seed:
            self.per_seed[name].to_csv(os.path.join(out, "per_seed", f"{name}.csv"))
            self.mean[name].to_csv(os.path.join(out, "summary", f"{name}_mean.csv"))
            self.std[name].to_csv(os.path.join(out, "summary", f"{name}_std.csv"))
            self.count[name].to_csv(os.path.join(out, "summary", f"{name}_count.csv"))
            self.formatted(name).to_csv(os.path.join(out, "summary", f"{name}_formatted.csv"))
        with open(os.path.join(out, "data", "prompt_examples.json"), "w", encoding="utf-8") as f:
            json.dump(self.prompt_examples, f, indent=2, default=str)
        with open(os.path.join(out, "run_summary.json"), "w", encoding="utf-8") as f:
            json.dump(dict(
                saved_at=time.strftime("%Y-%m-%d %H:%M:%S"),
                provider=dict(provider=self.provider.provider,
                              model_name=self.provider.model_name,
                              temperature=getattr(self.provider, "temperature", None),
                              reasoning_effort=getattr(self.provider, "reasoning_effort", None)),
                config=asdict(self.config),
                ablation=asdict(self.ablation) if self.ablation else None,
                seeds=list(self.config.seeds),
                items_per_seed=self.test_sets.groupby("seed").size().to_dict(),
                calls=dict(total=len(self.results), cached=int(self.results["cached"].sum()),
                           errors=int(self.results["error"].count()))),
                f, indent=2, default=str)
        self.plot(os.path.join(out, "plots"))
        return out

    def plot(self, folder: str) -> None:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                             "axes.spines.right": False, "axes.grid": True,
                             "grid.color": "#e6e5e0", "axes.axisbelow": True,
                             "legend.frameon": False})
        mean, std = self.mean[self.main_table], self.std[self.main_table]
        fig = self.plot_bars(plt, mean, std)
        fig.savefig(os.path.join(folder, "metric_summary.png"), dpi=150, bbox_inches="tight",
                    facecolor="white")
        plt.close(fig)
        if self.ablation is not None:
            fig = self.plot_sweeps(plt, mean, std)
            fig.savefig(os.path.join(folder, "shot_curves.png"), dpi=150, bbox_inches="tight",
                        facecolor="white")
            plt.close(fig)

    def plot_bars(self, plt, mean: pd.DataFrame, std: pd.DataFrame):
        keep = [i for i in mean.index if not str(i).startswith(("shots_k", "crowd_k"))
                or i == f"shots_k{getattr(self.ablation, 'property_shots', -1)}"]
        m, s = mean.loc[keep], std.loc[keep]
        colors = ["#2a78d6" if t == "strategy" else "#8a8984" if t == "reference" else "#c3c2b7"
                  for t in m["type"]]
        panels = [("mean_JSD", "Mean JSD"), ("het_wasserstein", "Heterogeneity distance"),
                  ("het_sd_ratio", "Spread ratio (1 = human)"), ("mean_MAE", "Mean absolute error")]
        fig, axes = plt.subplots(1, 4, figsize=(15, 0.4 * len(m) + 1.6), sharey=True)
        y = np.arange(len(m))
        for ax, (col, title) in zip(axes, panels):
            ax.barh(y, m[col], xerr=s[col], color=colors, height=0.7, edgecolor="white",
                    error_kw=dict(ecolor="#5f5e5a", elinewidth=1, capsize=3))
            if col == "het_sd_ratio":
                ax.axvline(1.0, color="#1f1f1e", lw=1, ls="--")
            ax.set_title(title, loc="left", fontsize=10)
            ax.grid(axis="y", visible=False)
        axes[0].set_yticks(y, list(m.index))
        axes[0].invert_yaxis()
        fig.suptitle(f"Mean ± SD over {len(self.config.seeds)} seeds "
                     f"({self.provider.model_name})", x=0.01, ha="left", fontsize=12)
        fig.tight_layout()
        return fig

    def plot_sweeps(self, plt, mean: pd.DataFrame, std: pd.DataFrame):
        sweeps = [("shots_k", "Own decisions", "#2a78d6"),
                  ("crowd_k", "Other people's decisions", "#eb6834")]
        panels = [("mean_JSD", "Mean JSD"), ("het_wasserstein", "Heterogeneity distance"),
                  ("het_sd_ratio", "Spread ratio (1 = human)"), ("mean_MAE", "Mean absolute error"),
                  ("indiv_agreement", "Individual agreement")]
        refs = [("baseline_marginal", "#c3c2b7", "--", "Marginal baseline"),
                ("human_retest", "#8a8984", ":", "Human retest"),
                ("fewshot_self", "#1f1f1e", "-.", "fewshot_self")]
        fig, axes = plt.subplots(1, len(panels), figsize=(4 * len(panels), 3.6))
        for ax, (col, title) in zip(axes, panels):
            for prefix, label, color in sweeps:
                rows = mean.index[mean.index.astype(str).str.startswith(prefix)]
                if len(rows) == 0:
                    continue
                order = mean.loc[rows, "n_shots"].sort_values().index
                x, v = mean.loc[order, "n_shots"], mean.loc[order, col]
                e = std.loc[order, col].fillna(0)
                ax.fill_between(x, v - e, v + e, color=color, alpha=0.15, linewidth=0)
                ax.plot(x, v, color=color, lw=2, marker="o", ms=4, label=label)
            for name, color, ls, label in refs:
                if name in mean.index and pd.notna(mean.at[name, col]):
                    ax.axhline(mean.at[name, col], color=color, ls=ls, lw=1.5, label=label)
            ax.set_title(title, loc="left", fontsize=10)
            ax.set_xlabel("Number of shots")
        axes[0].legend(fontsize=8)
        fig.suptitle(f"Shot sweeps, mean ± SD over {len(self.config.seeds)} seeds "
                     f"({self.provider.model_name})", x=0.01, ha="left", fontsize=12)
        fig.tight_layout()
        return fig


class ModelComparison:
    """Runs the same multi-seed evaluation for several models and tabulates the
    metrics side by side.

    Parameters
    ----------
    config : ExperimentConfig
        Run settings, shared by every model.
    dataset : Twin2KDataset
        Loaded dataset.
    providers : dict of str to LLMProvider
        Display label -> provider, in the order the models should appear.
    ablation : FewShotAblationConfig, optional
        Compare models on the few-shot ablation instead of the prompting strategies.
    metrics : tuple of str
        Metrics kept in the comparison tables.

    Attributes
    ----------
    runs : dict of str to MultiSeedEvaluation
    comparison : pandas.DataFrame
        Long table: model, predictor, metric, mean, std.
    table : pandas.DataFrame
        Rows predictor x model, one "mean ± std" column per metric.

    Methods
    -------
    run(parallel=False)
    by_metric(metric)
        Rows predictor, one "mean ± std" column per model.
    save(tag=None)
        Each model's full multi-seed output plus the comparison tables.
    """

    def __init__(self, config: ExperimentConfig, dataset: Twin2KDataset, providers: dict,
                 ablation: FewShotAblationConfig | None = None, metrics: tuple = KEY_METRICS):
        self.config = config
        self.dataset = dataset
        self.providers = providers
        self.ablation = ablation
        self.metrics = metrics
        self.runs = {}
        self.comparison = self.table = None

    def run(self, parallel: bool = False) -> pd.DataFrame:
        encoder = None
        if self.ablation is not None and "kate" in self.ablation.properties:
            encoder = FewShotAblation.build_encoder(self.ablation)
        rows = []
        for label, provider in self.providers.items():
            run = MultiSeedEvaluation(self.config, self.dataset, provider, self.ablation, encoder)
            run.run(parallel=parallel)
            self.runs[label] = run
            mean, std = run.mean[run.main_table], run.std[run.main_table]
            for predictor in mean.index:
                for metric in self.metrics:
                    rows.append(dict(model=label, predictor=predictor, type=mean.at[predictor, "type"],
                                     metric=metric, mean=mean.at[predictor, metric],
                                     std=std.at[predictor, metric]))
        self.comparison = pd.DataFrame(rows)
        c = self.comparison.assign(value=self.comparison["mean"].round(4).astype(str) + " ± "
                                   + self.comparison["std"].round(4).astype(str))
        self.table = c.pivot_table(index=["predictor", "model"], columns="metric",
                                   values="value", aggfunc="first", sort=False)[list(self.metrics)]
        return self.table

    def by_metric(self, metric: str) -> pd.DataFrame:
        c = self.comparison[self.comparison["metric"] == metric]
        return c.assign(value=c["mean"].round(4).astype(str) + " ± " + c["std"].round(4).astype(str)) \
            .pivot_table(index="predictor", columns="model", values="value", aggfunc="first",
                         sort=False)[list(self.providers)]

    def save(self, tag: str | None = None) -> str:
        tag = tag or time.strftime("model_comparison_%Y%m%d_%H%M%S")
        out = os.path.join(self.config.output_dir, tag)
        os.makedirs(os.path.join(out, "by_metric"), exist_ok=True)
        for label, run in self.runs.items():
            run.save(os.path.join(tag, "models", label.replace(" ", "_")))
        self.comparison.to_csv(os.path.join(out, "model_comparison_long.csv"), index=False)
        self.table.to_csv(os.path.join(out, "model_comparison.csv"))
        for metric in self.metrics:
            self.by_metric(metric).to_csv(os.path.join(out, "by_metric", f"{metric}.csv"))
        return out
