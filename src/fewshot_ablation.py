import json
import os
import shutil
import time
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from .config import ExperimentConfig
from .dataset import Twin2KDataset
from .experiment import DistributionAlignmentExperiment
from .metrics import DistributionMetrics
from .strategies import PromptStrategies
from .utils import task_rng


@dataclass
class FewShotAblationConfig:
    """Settings for the few-shot ablation.

    Parameters
    ----------
    shot_counts : tuple of int
        Shot counts for the number-of-shots sweep (same persona, random
        selection, true labels).
    include_zero_shot : bool
        Add a 0-shot condition (the `verbalized` prompt) as the sweep's anchor.
    property_shots : int
        Shot count used for every property condition. Its sweep condition
        (`shots_k<property_shots>`) is the reference they are compared with and
        is always run, even if it is not in `shot_counts`.
    properties : tuple of str
        Property conditions to run:
        "random_labels"           same shots, purchase decisions replaced by coin flips
        "flipped_labels"          same shots, every purchase decision reversed
        "other_persona"           true shots from a different, randomly chosen twin
        "nearest_persona"         true shots from the twin whose demographics match
                                  this twin's most closely
        "kate"                    the twin's shots for the products most similar to the
                                  target product (KATE retrieval)
        "synthetic"               synthetic products with synthetic labels
        "synthetic_person_labels" synthetic products carrying the twin's real decisions
        "fewshot_self"            the original `fewshot_self` strategy, exactly as in the
                                  main experiment (`config.fewshot_k` shots chosen by
                                  `Twin2KDataset.fewshot_pool`)
    crowd_shot_counts : tuple of int
        Shot counts for the crowd sweep, which asks how many decisions from
        other people match `fewshot_self`. Empty to skip.
    crowd_mode : {"many_people", "one_person"}
        "many_people": each shot is one decision from a different random twin.
        "one_person": all shots come from one random other twin (at most 39).
    synthetic_size : int
        Rows in the synthetic shot pool.
    synthetic_path : str
        Excel file for the synthetic pool; generated once, then reused.
    kate_model : str
        Hugging Face encoder for KATE, or "tfidf" for a TF-IDF encoder (no torch).
    kate_device : str or None
        "cuda" or "cpu"; None picks CUDA when available.
    kate_batch_size : int
        Encoder batch size.
    """

    shot_counts: tuple = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 15, 20, 25, 30)
    include_zero_shot: bool = True
    property_shots: int = 10
    properties: tuple = (
        "fewshot_self",
        "random_labels",
        "flipped_labels",
        "other_persona",
        "nearest_persona",
        "kate",
        "synthetic",
        "synthetic_person_labels",
    )
    crowd_shot_counts: tuple = (1, 2, 5, 10, 15, 20, 30, 40, 50)
    crowd_mode: str = "many_people"
    synthetic_size: int = 100
    synthetic_path: str = "data/synthetic_shots.xlsx"
    kate_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    kate_device: str | None = None
    kate_batch_size: int = 64


@dataclass
class ShotCondition:
    """One ablation condition.

    Parameters
    ----------
    name : str
        Label used in every output table.
    n_shots : int
        Demonstrations in the prompt (0 = zero-shot).
    source : {"same", "other", "nearest", "crowd", "synthetic"}
        Whose demonstrations are shown.
    selection : {"random", "kate", "original"}
        How demonstrations are chosen ("original" = `Twin2KDataset.fewshot_pool`).
    labels : {"true", "random", "flipped", "synthetic", "person"}
        Which purchase decisions the demonstrations carry.
    """

    name: str
    n_shots: int
    source: str = "same"
    selection: str = "random"
    labels: str = "true"

    def __str__(self) -> str:
        return self.name


PROPERTY_CONDITIONS = {
    "random_labels": dict(labels="random"),
    "flipped_labels": dict(labels="flipped"),
    "other_persona": dict(source="other"),
    "nearest_persona": dict(source="nearest"),
    "kate": dict(selection="kate"),
    "synthetic": dict(source="synthetic", labels="synthetic"),
    "synthetic_person_labels": dict(source="synthetic", labels="person"),
    "fewshot_self": dict(selection="original"),
}


class SyntheticShots:
    """Pool of synthetic demonstrations with meaningless product names.

    Products, categories, prices and decisions are random, so the shots keep
    the demonstration format but carry no real-world meaning.
    """

    SYLLABLES = (
        "bra",
        "vel",
        "mor",
        "tin",
        "qua",
        "zel",
        "ro",
        "fen",
        "dax",
        "lu",
        "pim",
        "sor",
        "kel",
        "vo",
        "nar",
        "tus",
        "gri",
        "o",
        "lem",
        "pha",
    )
    SIZES = ("6 oz", "12 oz", "16 oz", "1 lb", "24 ct", "2 pack", "500 ml", "1 gal")

    @classmethod
    def generate(cls, n: int = 100, seed: int = 0) -> pd.DataFrame:
        rng = np.random.default_rng(seed)
        word = lambda: "".join(
            rng.choice(cls.SYLLABLES, rng.integers(2, 4))
        ).capitalize()
        return pd.DataFrame(
            dict(
                shot_id=[f"S{i + 1:03d}" for i in range(n)],
                product=[
                    f"{word()} {word()}, {rng.choice(cls.SIZES)}" for _ in range(n)
                ],
                category=[word() for _ in range(n)],
                price=np.round(rng.uniform(0.5, 15.0, n), 2),
                answer=(rng.random(n) < 0.5).astype(int),
            )
        )

    @classmethod
    def load_or_generate(cls, path: str, n: int = 100, seed: int = 0) -> pd.DataFrame:
        if os.path.exists(path):
            return pd.read_excel(path)
        df = cls.generate(n, seed)
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        df.to_excel(path, index=False)
        return df


class ProductEncoder:
    """Mean-pooled embeddings from a Hugging Face encoder (BertEncoder from prompts.py).

    Parameters
    ----------
    model_path : str
        Local path or Hugging Face id.
    device : str or None
        "cuda" or "cpu"; None picks CUDA when available.
    batch_size : int
    max_length : int
    """

    def __init__(
        self,
        model_path: str,
        device: str | None = None,
        batch_size: int = 64,
        max_length: int = 128,
    ):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.batch_size, self.max_length = batch_size, max_length
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModel.from_pretrained(model_path).to(self.device).eval()

    def encode(self, texts: list[str]) -> np.ndarray:
        out = []
        for start in range(0, len(texts), self.batch_size):
            inputs = self.tokenizer(
                texts[start : start + self.batch_size],
                return_tensors="pt",
                truncation=True,
                padding=True,
                max_length=self.max_length,
            ).to(self.device)
            with self.torch.no_grad():
                hidden = self.model(**inputs).last_hidden_state
            mask = inputs["attention_mask"].unsqueeze(-1).float()
            out.append(
                ((hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)).cpu().numpy()
            )
        return np.concatenate(out)


class TfidfEncoder:
    """TF-IDF product embeddings; a lightweight KATE encoder without torch."""

    def encode(self, texts: list[str]) -> np.ndarray:
        from sklearn.feature_extraction.text import TfidfVectorizer

        return TfidfVectorizer().fit_transform(texts).toarray()


class KATESelector:
    """Ranks products by embedding similarity to a target product (KATE).

    Parameters
    ----------
    products : pandas.DataFrame
        One row per product with `product_id`, `product` and `category`.
    encoder : ProductEncoder or TfidfEncoder
        Any object with `encode(texts) -> numpy.ndarray`.
    """

    def __init__(self, products: pd.DataFrame, encoder):
        self.ids = products["product_id"].tolist()
        texts = (products["category"] + ": " + products["product"]).tolist()
        emb = encoder.encode(texts)
        emb = emb / np.clip(np.linalg.norm(emb, axis=1, keepdims=True), 1e-9, None)
        self.similarity = pd.DataFrame(emb @ emb.T, index=self.ids, columns=self.ids)

    def rank(self, product_id: str) -> pd.Series:
        return (
            self.similarity.loc[product_id]
            .drop(product_id)
            .sort_values(ascending=False)
        )


class AblationMetrics(DistributionMetrics):
    """DistributionMetrics that scores every ablation condition as a probability."""

    def strategy_shares(self, strategy, valid: pd.DataFrame) -> np.ndarray:
        cells = (
            valid.groupby(["pid", self.unit])["value"]
            .mean()
            .rename("prob")
            .reset_index()
        )
        return self.simulate_shares(cells)


class FewShotAblation(DistributionAlignmentExperiment):
    """Ablation of `fewshot_self`: how many, whose, which, and what demonstrations.

    Every condition uses the `fewshot_self` prompt (probability answer) and
    differs only in the demonstrations. Within a twin x product, random draws
    are shared across conditions: the sweep is nested (the first k of the same
    ordering), and property conditions reuse the reference condition's shots,
    so each comparison changes one thing.

    Parameters
    ----------
    config : ExperimentConfig
        Run settings (`prob_samples` calls per item and condition).
    dataset : Twin2KDataset
        Loaded marketing dataset with a selected test set.
    strategies : PromptStrategies
        Prompt templates (`fewshot_self`, `verbalized`) and parsers.
    provider : LLMProvider
        LLM backend.
    ablation : FewShotAblationConfig
        Conditions to run.
    encoder : object, optional
        KATE encoder; built from `ablation.kate_model` when omitted.

    Attributes
    ----------
    conditions : list of ShotCondition
    synthetic_shots : pandas.DataFrame
    results : pandas.DataFrame
        One row per call, with condition settings and the shots used.
    metrics : pandas.DataFrame
        All metrics for every condition, baseline and the human retest.
    main_results : pandas.DataFrame
        Distributional, then mean-level metrics, with condition settings.
    vs_baselines : pandas.DataFrame
        Every condition against every baseline and the human retest.
    property_effects : pandas.DataFrame
        Change of each property condition from the reference condition.
    crowd_match : pandas.DataFrame
        For each metric, the fewest crowd shots that are at least as good as
        `fewshot_self` (or the reference when `fewshot_self` is not run).
    group_results : pandas.DataFrame
        All metrics within each product group.

    Methods
    -------
    select_shots(condition, item)
        Demonstrations for one condition and test item.
    pilot(n_items=None, parallel=False)
    run(parallel=False)
    evaluate()
    save(tag=None)
    """

    KEY_METRICS = (
        "mean_JSD",
        "het_wasserstein",
        "het_sd_ratio",
        "mean_MAE",
        "pattern_r",
        "indiv_agreement",
    )
    REFERENCES = (
        "baseline_marginal",
        "baseline_uniform",
        "baseline_mean_delta",
        "human_retest",
    )

    def __init__(
        self,
        config: ExperimentConfig,
        dataset: Twin2KDataset,
        strategies: PromptStrategies,
        provider,
        ablation: FewShotAblationConfig,
        encoder=None,
    ):
        super().__init__(config, dataset, strategies, provider)
        self.metrics_engine = AblationMetrics(config, "product_id")
        self.ablation = ablation
        self.conditions = self.build_conditions()
        self.reference = f"shots_k{ablation.property_shots}"
        self.synthetic_shots = SyntheticShots.load_or_generate(
            ablation.synthetic_path, ablation.synthetic_size, config.seed
        )
        self.kate = None
        if "kate" in ablation.properties:
            encoder = encoder or self.build_encoder(ablation)
            products = (
                pd.concat([dataset.items, dataset.reference_items])
                .drop_duplicates("product_id")
                .sort_values("product_id")
            )
            self.kate = KATESelector(products, encoder)
        ref = dataset.reference_items
        self.by_pid = dict(tuple(ref.groupby("pid")))
        self.all_pids = sorted(self.by_pid)
        test_pids = dataset.test_items["pid"].unique()
        self.donors = {
            pid: task_rng(config.seed, "donor", pid).choice(
                [p for p in self.all_pids if p != pid]
            )
            for pid in test_pids
        }
        if "nearest_persona" in ablation.properties:
            self.nearest = {pid: dataset.nearest_demographic(pid) for pid in test_pids}
        self.main_results = self.vs_baselines = self.property_effects = None
        self.crowd_match = None

    @staticmethod
    def build_encoder(ablation: FewShotAblationConfig):
        if ablation.kate_model == "tfidf":
            return TfidfEncoder()
        return ProductEncoder(
            ablation.kate_model, ablation.kate_device, ablation.kate_batch_size
        )

    def build_conditions(self) -> list:
        a = self.ablation
        ks = set(a.shot_counts) | ({0} if a.include_zero_shot else set())
        ks = sorted(ks | ({a.property_shots} if a.properties else set()))
        sweep = [ShotCondition(f"shots_k{k}", k) for k in ks]
        props = [
            ShotCondition(
                p,
                self.config.fewshot_k if p == "fewshot_self" else a.property_shots,
                **PROPERTY_CONDITIONS[p],
            )
            for p in a.properties
        ]
        crowd = [
            ShotCondition(f"crowd_k{k}", k, source="crowd") for k in a.crowd_shot_counts
        ]
        return sweep + props + crowd

    def crowd_shots(self, pid: str, target: str, k: int) -> pd.DataFrame:
        seed = self.config.seed
        if self.ablation.crowd_mode == "one_person":
            donor = self.by_pid[self.donors[pid]]
            donor = donor[donor["product_id"] != target]
            return donor.iloc[
                task_rng(seed, "shots", pid, target).permutation(len(donor))
            ]
        others = [p for p in self.all_pids if p != pid]
        order = task_rng(seed, "crowd", pid, target).permutation(len(others))[:k]
        rows = []
        for i in order:
            pool = self.by_pid[others[i]]
            pool = pool[pool["product_id"] != target]
            rows.append(
                pool.iloc[
                    [
                        task_rng(seed, "crowd", pid, target, others[i]).integers(
                            len(pool)
                        )
                    ]
                ]
            )
        return pd.concat(rows)

    def select_shots(self, condition: ShotCondition, item: pd.Series) -> pd.DataFrame:
        pid, target, k = item["pid"], item["product_id"], condition.n_shots
        ref, seed = self.dataset.reference_items, self.config.seed
        own = ref[(ref["pid"] == pid) & (ref["product_id"] != target)]
        own = own.iloc[task_rng(seed, "shots", pid, target).permutation(len(own))]

        if condition.source == "synthetic":
            pool = self.synthetic_shots
            shots = pool.iloc[
                task_rng(seed, "synthetic", pid, target).permutation(len(pool))
            ]
        elif condition.source in ("other", "nearest"):
            donor = (
                self.donors[pid] if condition.source == "other" else self.nearest[pid]
            )
            donor = self.by_pid[donor]
            donor = donor[donor["product_id"] != target]
            shots = donor.iloc[
                task_rng(seed, "shots", pid, target).permutation(len(donor))
            ]
        elif condition.source == "crowd":
            shots = self.crowd_shots(pid, target, k)
        else:
            shots = own
        if condition.selection == "original":
            shots = self.dataset.fewshot_pool(pid, target)
        if condition.selection == "kate":
            order = self.kate.rank(target).index
            shots = (
                shots.set_index("product_id")
                .loc[[p for p in order if p in set(shots["product_id"])]]
                .reset_index()
            )
        shots = shots.head(k).copy()

        if condition.labels == "random":
            shots["answer"] = task_rng(seed, "labels", pid, target).integers(
                0, 2, len(shots)
            )
        elif condition.labels == "flipped":
            shots["answer"] = 1 - shots["answer"]
        elif condition.labels == "person":
            shots["answer"] = own["answer"].head(len(shots)).to_numpy()
        return shots

    def _tasks(self, condition: ShotCondition, items: pd.DataFrame) -> list:
        return [
            (condition, row, s)
            for _, row in items.iterrows()
            for s in range(self.config.prob_samples)
        ]

    def _run_one(self, condition: ShotCondition, item: pd.Series, s: int) -> dict:
        pid, unit = item["pid"], item["product_id"]
        persona = self.dataset.build_persona(pid)
        shots = self.select_shots(condition, item)
        prompt = (
            self.strategies.verbalized(persona, item)
            if condition.n_shots == 0
            else self.strategies.fewshot_self(persona, item, shots)
        )
        prompt.strategy = condition.name
        out = self.call_llm(prompt, s)
        prompt_id = self._remember(
            prompt, out["response"], pid=pid, unit=unit, sample_idx=s
        )
        value = self.strategies.parse(prompt, out["response"])
        sampled = (
            None
            if value is None
            else float(
                task_rng(self.config.seed, condition.name, pid, unit, s).random()
                < value
            )
        )
        id_col = "shot_id" if condition.source == "synthetic" else "product_id"
        return dict(
            strategy=condition.name,
            n_shots=condition.n_shots,
            source=condition.source,
            selection=condition.selection,
            labels=condition.labels,
            pid=pid,
            product_id=unit,
            product=item["product"],
            product_group=item["product_group"],
            price=item["price"],
            price_ratio=item["price_ratio"],
            condition=item["condition"],
            human_answer=item["answer"],
            sample_idx=s,
            shots_used=len(shots),
            shots_purchase_rate=float(shots["answer"].mean()) if len(shots) else None,
            shot_ids="|".join(shots[id_col].astype(str)) if len(shots) else "",
            shot_pids="|".join(shots["pid"].astype(str)) if "pid" in shots else "",
            prompt_kind=prompt.kind,
            prompt_id=prompt_id,
            value=value,
            sampled_answer=sampled,
            parse_ok=value is not None,
            **out,
            provider=self.provider.provider,
            model=self.provider.model_name,
        )

    def n_calls_planned(self) -> int:
        return len(self.test_items) * self.config.prob_samples * len(self.conditions)

    def pilot(self, n_items: int | None = None, parallel: bool = False) -> pd.DataFrame:
        items = self.test_items.sample(
            n_items or self.config.pilot_items, random_state=self.config.seed
        )
        res = self._run(self.conditions, items, parallel)
        summary = res.groupby("strategy", sort=False).agg(
            parse_fail_rate=("parse_ok", lambda v: 1 - v.mean()),
            errors=("error", "count"),
            mean_predicted=("value", "mean"),
        )
        summary["human_rate"] = items["answer"].mean()
        return summary

    def run(self, parallel: bool = False) -> pd.DataFrame:
        self.results = self._run(self.conditions, self.test_items, parallel)
        return self.results

    def evaluate(self) -> pd.DataFrame:
        super().evaluate()
        settings = pd.DataFrame([asdict(c) for c in self.conditions]).set_index("name")
        cols = [
            "type",
            "n_shots",
            "source",
            "selection",
            "labels",
            "mean_JSD",
            "JSD_CI_low",
            "JSD_CI_high",
            "het_wasserstein",
            "het_sd_ratio",
            "mean_MAE",
            "pattern_r",
            "indiv_agreement",
            "indiv_brier",
            "parse_fail_rate",
            "n_calls",
        ]
        self.main_results = self.metrics.join(settings)[cols]
        self.vs_baselines = self.compare_with_baselines()
        self.property_effects = self.compare_with_reference()
        self.crowd_match = self.match_crowd()
        return self.main_results

    def summary_tables(self) -> dict:
        return {
            "main_results": self.main_results,
            "property_effects": self.property_effects,
            "crowd_match": self.crowd_match,
            "metrics_by_group": self.group_results,
        }

    def match_crowd(self) -> pd.DataFrame:
        m = self.metrics
        crowd = m.loc[[c.name for c in self.conditions if c.source == "crowd"]]
        if crowd.empty:
            return pd.DataFrame()
        target = "fewshot_self" if "fewshot_self" in m.index else self.reference
        ks = self.main_results.loc[crowd.index, "n_shots"]
        rows = []
        for k in self.KEY_METRICS:
            good = [
                n
                for n, v in zip(ks, crowd[k])
                if not self.better(k, m.at[target, k], v)
            ]
            if k == "het_sd_ratio":
                best = (crowd[k] - 1).abs().idxmin()
            elif k in ("pattern_r", "indiv_agreement"):
                best = crowd[k].idxmax()
            else:
                best = crowd[k].idxmin()
            rows.append(
                dict(
                    metric=k,
                    target=target,
                    target_value=m.at[target, k],
                    matched=float(bool(good)),
                    match_shots=int(min(good)) if good else np.nan,
                    best_crowd_shots=int(ks[best]),
                    best_crowd_value=crowd.at[best, k],
                )
            )
        return pd.DataFrame(rows).set_index("metric")

    @staticmethod
    def better(metric: str, value: float, other: float) -> bool:
        if metric == "het_sd_ratio":
            return abs(value - 1) < abs(other - 1)
        if metric in ("pattern_r", "indiv_agreement"):
            return value > other
        return value < other

    def compare_with_baselines(self) -> pd.DataFrame:
        m = self.metrics
        rows = [
            dict(
                predictor=c.name,
                reference=b,
                metric=k,
                value=m.at[c.name, k],
                reference_value=m.at[b, k],
                difference=m.at[c.name, k] - m.at[b, k],
                better=self.better(k, m.at[c.name, k], m.at[b, k]),
            )
            for c in self.conditions
            for b in self.REFERENCES
            for k in self.KEY_METRICS
            if pd.notna(m.at[b, k])
        ]
        return pd.DataFrame(rows)

    def compare_with_reference(self) -> pd.DataFrame:
        m = self.metrics
        props = [
            c.name
            for c in self.conditions
            if not c.name.startswith(("shots_k", "crowd_k"))
        ]
        out = pd.DataFrame(
            {
                f"{k}_change": m.loc[props, k] - m.at[self.reference, k]
                for k in self.KEY_METRICS
            }
        )
        return out.join(m.loc[props, list(self.KEY_METRICS)]).rename_axis("property")

    def save(self, tag: str | None = None) -> str:
        return AblationReporter(self).save(tag)


class AblationReporter:
    """Saves a FewShotAblation run to `<config.output_dir>/<tag>/`.

    Self-contained: it does not depend on ResultsReporter.

    Parameters
    ----------
    experiment : FewShotAblation
        An ablation after `run()`; `evaluate()` is called if needed.

    Notes
    -----
    Folder layout::

        per_call_results.csv      one row per call, with condition settings and shots
        summary/
          main_results.csv        distributional and mean metrics per condition,
                                  baselines and human retest (main table)
          vs_baselines.csv        each condition against each baseline and retest
          property_effects.csv    each property against the reference condition
          shots_curve.csv         main results for the number-of-shots sweep
          crowd_curve.csv         main results for the crowd sweep
          crowd_match.csv         fewest crowd shots matching fewshot_self, per metric
          metrics_by_group.csv    all metrics within each product group
          condition_rates.csv, token_usage.csv, run_summary.json
        data/                     test_items.csv, synthetic_shots.xlsx, dataset_report.json
        prompts/                  one example prompt and response per condition
        plots/                    shots_curve, crowd_curve, property_effects,
                                  property_heterogeneity, property_demand_curves (.png)
    """

    STYLE = {
        "shots_k0": ("#6250d6", "X"),
        "fewshot_self": ("#1f1f1e", "*"),
        "random_labels": ("#eb6834", "s"),
        "flipped_labels": ("#d03b3b", "x"),
        "nearest_persona": ("#0b8f8f", "h"),
        "other_persona": ("#1baf7a", "^"),
        "kate": ("#eda100", "D"),
        "synthetic": ("#e87ba4", "v"),
        "synthetic_person_labels": ("#008300", "P"),
    }
    LINE = "#2a78d6"
    HUMAN, RETEST, BASELINE = "#1f1f1e", "#8a8984", "#c3c2b7"
    INK, MUTED, GRID = "#1f1f1e", "#5f5e5a", "#e6e5e0"

    def __init__(self, experiment: FewShotAblation):
        self.exp = experiment
        self.cfg = experiment.config

    def style(self, name: str) -> tuple:
        return self.STYLE.get(name, (self.LINE, "o"))

    @staticmethod
    def write_json(path: str, obj) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2, default=str)

    def save_prompts(self, folder: str) -> None:
        md = ["# Prompt examples\n\nOne real call per condition from this run.\n"]
        for name, ex in self.exp.prompt_examples.items():
            ctx = ", ".join(
                f"{k}={ex[k]}" for k in ("pid", "unit", "sample_idx") if k in ex
            )
            with open(os.path.join(folder, f"{name}.txt"), "w", encoding="utf-8") as f:
                f.write(
                    f"=== {name} ({ex['kind']}) | {ctx} ===\n\n--- SYSTEM ---\n"
                    f"{ex['system']}\n\n--- USER ---\n{ex['user']}\n\n"
                    f"--- RESPONSE ---\n{ex['response']}\n"
                )
            md.append(
                f"## {name}\n\n*{ex['kind']} | {ctx}*\n\n**System**\n\n```\n"
                f"{ex['system']}\n```\n\n**User**\n\n```\n{ex['user']}\n```\n\n"
                f"**Response**\n\n```\n{ex['response']}\n```\n"
            )
        with open(os.path.join(folder, "examples.md"), "w", encoding="utf-8") as f:
            f.write("\n".join(md))
        self.write_json(os.path.join(folder, "examples.json"), self.exp.prompt_examples)

    def save(self, tag: str | None = None) -> str:
        exp = self.exp
        if exp.main_results is None:
            exp.evaluate()
        out = os.path.join(
            self.cfg.output_dir, tag or time.strftime("fewshot_ablation_%Y%m%d_%H%M%S")
        )
        for sub in ("summary", "data", "prompts", "plots"):
            os.makedirs(os.path.join(out, sub), exist_ok=True)
        s, d = os.path.join(out, "summary"), os.path.join(out, "data")

        exp.results.to_csv(os.path.join(out, "per_call_results.csv"), index=False)
        exp.main_results.to_csv(os.path.join(s, "main_results.csv"))
        exp.vs_baselines.to_csv(os.path.join(s, "vs_baselines.csv"), index=False)
        exp.property_effects.to_csv(os.path.join(s, "property_effects.csv"))
        self.sweep().to_csv(os.path.join(s, "shots_curve.csv"))
        if not exp.crowd_match.empty:
            self.sweep("crowd_k").to_csv(os.path.join(s, "crowd_curve.csv"))
            exp.crowd_match.to_csv(os.path.join(s, "crowd_match.csv"))
        exp.group_results.to_csv(os.path.join(s, "metrics_by_group.csv"))
        exp.condition_table().to_csv(os.path.join(s, "condition_rates.csv"))
        exp.token_usage().to_csv(os.path.join(s, "token_usage.csv"))
        self.write_json(
            os.path.join(s, "run_summary.json"),
            dict(
                started_at=exp.started_at,
                saved_at=time.strftime("%Y-%m-%d %H:%M:%S"),
                config=asdict(self.cfg),
                ablation=asdict(exp.ablation),
                conditions=[asdict(c) for c in exp.conditions],
                reference=exp.reference,
                test_set=dict(
                    items=len(exp.test_items), twins=exp.test_items["pid"].nunique()
                ),
                calls=dict(
                    total=len(exp.results), errors=int(exp.results["error"].count())
                ),
            ),
        )

        exp.test_items.to_csv(os.path.join(d, "test_items.csv"), index=False)
        exp.synthetic_shots.to_excel(
            os.path.join(d, "synthetic_shots.xlsx"), index=False
        )
        self.write_json(os.path.join(d, "dataset_report.json"), exp.dataset.report)
        self.save_prompts(os.path.join(out, "prompts"))
        self.plot(os.path.join(out, "plots"))
        return out

    def sweep(self, prefix: str = "shots_k") -> pd.DataFrame:
        m = self.exp.main_results
        return m[m.index.str.startswith(prefix)].sort_values("n_shots")

    def plot(self, folder: str) -> None:
        plt = self.pyplot()
        exp = self.exp
        props = [exp.reference] + [
            c.name
            for c in exp.conditions
            if not c.name.startswith(("shots_k", "crowd_k"))
        ]
        m = exp.metrics
        subset = m.loc[props + [i for i in m.index if m.at[i, "type"] != "strategy"]]
        own = ("Own decisions", self.sweep(), self.LINE)
        self.savefig(
            self.plot_curves(plt, [own], "Effect of the number of demonstrations"),
            os.path.join(folder, "shots_curve.png"),
        )
        if not exp.crowd_match.empty:
            crowd = ("Other people's decisions", self.sweep("crowd_k"), "#eb6834")
            target = exp.crowd_match["target"].iloc[0]
            self.savefig(
                self.plot_curves(
                    plt,
                    [own, crowd],
                    f"How many other people's decisions match {target}",
                    target,
                ),
                os.path.join(folder, "crowd_curve.png"),
            )
        self.savefig(
            self.plot_metric_summary(plt, subset),
            os.path.join(folder, "property_effects.png"),
        )
        self.savefig(
            self.plot_heterogeneity(plt, props),
            os.path.join(folder, "property_heterogeneity.png"),
        )
        self.savefig(
            self.plot_demand_curves(plt, props),
            os.path.join(folder, "property_demand_curves.png"),
        )

    def plot_curves(self, plt, curves: list, title: str, target: str | None = None):
        m = self.exp.metrics
        panels = [
            ("mean_JSD", "Mean JSD (lower is better)"),
            ("het_wasserstein", "Heterogeneity distance (lower is better)"),
            ("het_sd_ratio", "Spread ratio (1 = human spread)"),
            ("mean_MAE", "Mean absolute error (lower is better)"),
            ("indiv_agreement", "Individual agreement (higher is better)"),
        ]
        refs = [
            ("baseline_marginal", self.BASELINE, "--", "Marginal baseline"),
            ("human_retest", self.RETEST, ":", "Human retest"),
        ]
        if target:
            refs.append((target, self.INK, "-.", target))
        fig, axes = plt.subplots(1, len(panels), figsize=(4 * len(panels), 3.6))
        for ax, (col, panel_title) in zip(axes, panels):
            for label, sweep, color in curves:
                x = sweep["n_shots"].to_numpy(float)
                if col == "mean_JSD":
                    ax.fill_between(
                        x,
                        sweep["JSD_CI_low"].astype(float),
                        sweep["JSD_CI_high"].astype(float),
                        color=color,
                        alpha=0.15,
                        linewidth=0,
                    )
                ax.plot(
                    x,
                    sweep[col].astype(float),
                    color=color,
                    lw=2,
                    marker="o",
                    ms=5,
                    markeredgecolor="white",
                    label=label,
                )
            for name, color, ls, label in refs:
                if pd.notna(m.at[name, col]):
                    ax.axhline(m.at[name, col], color=color, ls=ls, lw=1.5, label=label)
            if col == "het_sd_ratio":
                ax.axhline(1.0, color=self.INK, lw=1, ls="--")
            ax.set_title(panel_title, loc="left", fontsize=10)
            ax.set_xlabel("Number of shots")
        axes[0].legend(fontsize=8, loc="best")
        fig.suptitle(title, x=0.01, ha="left", fontsize=12, color=self.INK)
        fig.tight_layout()
        return fig

    def pyplot(self):
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plt.rcParams.update(
            {
                "font.size": 10,
                "axes.edgecolor": self.GRID,
                "axes.labelcolor": self.MUTED,
                "xtick.color": self.MUTED,
                "ytick.color": self.MUTED,
                "axes.titlecolor": self.INK,
                "axes.spines.top": False,
                "axes.spines.right": False,
                "axes.grid": True,
                "grid.color": self.GRID,
                "grid.linewidth": 0.6,
                "axes.axisbelow": True,
                "legend.frameon": False,
                "figure.dpi": 150,
            }
        )
        return plt

    @staticmethod
    def savefig(fig, path: str) -> None:
        import matplotlib.pyplot as plt

        fig.savefig(path, bbox_inches="tight", facecolor="white")
        plt.close(fig)

    def plot_demand_curves(self, plt, strategies: list):
        ct = self.exp.condition_table()
        x = np.arange(len(ct))
        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        ax.plot(
            x,
            ct["human"],
            color=self.HUMAN,
            lw=2.5,
            marker="o",
            ms=8,
            label="Human",
            zorder=5,
        )
        if "human_retest" in ct:
            ax.plot(
                x,
                ct["human_retest"],
                color=self.RETEST,
                lw=2,
                ls="--",
                marker="o",
                ms=7,
                label="Human retest",
            )
        for s in strategies:
            c, m = self.style(s)
            ax.plot(
                x,
                ct[s],
                color=c,
                lw=2,
                marker=m,
                ms=8,
                label=s,
                markeredgecolor="white",
                markeredgewidth=1.5,
            )
        ax.set_xticks(x, [str(i) for i in ct.index], rotation=0 if len(ct) <= 6 else 45)
        ax.set(
            ylim=(0, 1),
            ylabel="Purchase rate",
            xlabel=f"Condition ({self.cfg.condition_key})",
        )
        ax.set_title("Purchase rate by condition", loc="left", fontsize=12)
        ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=9)
        return fig

    def plot_heterogeneity(self, plt, strategies: list):
        exp, me = self.exp, self.exp.metrics_engine
        human = me.human_shares(exp.test_items)
        cols = min(3, len(strategies))
        rows = int(np.ceil(len(strategies) / cols))
        fig, axes = plt.subplots(
            rows,
            cols,
            figsize=(3.6 * cols, 2.9 * rows),
            sharex=True,
            sharey=True,
            squeeze=False,
        )
        bins = np.linspace(0, 1, 11)
        for ax, s in zip(axes.flat, strategies):
            valid = exp.results[exp.results["strategy"] == s].dropna(subset=["value"])
            ax.hist(
                human,
                bins=bins,
                density=True,
                color=self.BASELINE,
                edgecolor="white",
                linewidth=2,
                label="Human",
            )
            ax.hist(
                me.strategy_shares(s, valid),
                bins=bins,
                density=True,
                histtype="step",
                color=self.style(s)[0],
                lw=2,
                label=s,
            )
            ax.set_title(
                f"{s}  (SD ratio {exp.metrics.loc[s, 'het_sd_ratio']:.2f})",
                loc="left",
                fontsize=10,
            )
            ax.legend(fontsize=8, loc="upper right")
        for ax in axes.flat[len(strategies) :]:
            ax.set_visible(False)
        for ax in axes[-1]:
            ax.set_xlabel("Share of products purchased")
        for ax in axes[:, 0]:
            ax.set_ylabel("Density")
        fig.suptitle(
            "Per-twin purchase share: condition vs human",
            x=0.01,
            ha="left",
            fontsize=12,
            color=self.INK,
        )
        fig.tight_layout()
        return fig

    def plot_metric_summary(self, plt, metrics: pd.DataFrame):
        m = metrics.sort_values(
            "type",
            key=lambda t: t.map({"strategy": 0, "baseline": 1, "reference": 2}),
            kind="stable",
        )
        colors = [
            (
                self.style(p)[0]
                if t == "strategy"
                else self.RETEST if t == "reference" else self.BASELINE
            )
            for p, t in zip(m.index, m["type"])
        ]
        panels = [
            ("mean_JSD", "Mean JSD (lower is better)", None),
            ("het_wasserstein", "Heterogeneity distance (lower is better)", None),
            ("het_sd_ratio", "Spread ratio (1 = human spread)", 1.0),
            ("mean_MAE", "Mean absolute error (lower is better)", None),
        ]
        fig, axes = plt.subplots(1, 4, figsize=(15, 0.42 * len(m) + 1.6), sharey=True)
        y = np.arange(len(m))
        for ax, (col, title, ref) in zip(axes, panels):
            vals = m[col].to_numpy(float)
            ax.barh(y, vals, color=colors, height=0.7, edgecolor="white", linewidth=2)
            label_x = vals
            if col == "mean_JSD":
                hi = m["JSD_CI_high"].to_numpy(float)
                ax.errorbar(
                    vals,
                    y,
                    xerr=[vals - m["JSD_CI_low"].to_numpy(float), hi - vals],
                    fmt="none",
                    ecolor=self.MUTED,
                    elinewidth=1,
                    capsize=3,
                )
                label_x = np.fmax(vals, hi)
            if ref:
                ax.axvline(ref, color=self.INK, lw=1, ls="--")
            for yi, v, lx in zip(y, vals, label_x):
                ax.text(lx, yi, f"  {v:.3f}", va="center", fontsize=8, color=self.INK)
            ax.set_title(title, loc="left", fontsize=10)
            ax.grid(axis="y", visible=False)
            ax.margins(x=0.25)
        axes[0].set_yticks(y, list(m.index))
        axes[0].invert_yaxis()
        fig.suptitle(
            "Conditions vs baselines (grey) and human retest (dark grey)",
            x=0.01,
            ha="left",
            fontsize=12,
            color=self.INK,
        )
        fig.tight_layout()
        return fig
