"""Treatment and ablation pipeline.

Serves: RO1, RO2, RO3, RO4 | Phase 2.8.

One CV-JD pair is turned into a final question set by loading cached profiles,
computing a gap matrix when the arm needs one, generating a candidate pool,
applying the competency budget, filtering redundant questions, and selecting
the final N. Every set stores provenance: the pool, accepted and rejected
questions with reasons, and scores.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from qgen.config import is_unset, load_yaml
from qgen.data.pair_llm import load_pairs_with_llm_texts
from qgen.data.splits import verify_splits
from qgen.diversity.budget import CompetencyBudget, allocate
from qgen.diversity.redundancy import (
    EmbeddingCache,
    RedundancyFilter,
    filter_model_name,
    load_thresholds,
    require_fitted_thresholds,
)
from qgen.diversity.select import SelectionError, selector_from_config
from qgen.evaluation.baseline_freeze import file_sha256, git_blob_hash, verify_freeze
from qgen.evaluation.competency import CompetencyClassifier, load_prompt
from qgen.evaluation.metrics import DIMENSIONS
from qgen.gap.base import GapInput, Requirement, load_gap_config
from qgen.gap.eval_run import make_computer
from qgen.gap.lexical import LexicalGap
from qgen.gap.llm_gap import LlmGap, build_gap_messages
from qgen.gap.llm_gap import load_prompt as load_gap_prompt
from qgen.generation.pool import PoolGenerator, pool_targets
from qgen.llm.client import LLMClient
from qgen.llm.cost import estimate_call_cost_usd
from qgen.llm.tokens import count_chat_tokens
from qgen.prompts.baseline import load_generation_common

PILOT_ARMS = ("treatment_full", "instructed_plus_filter")
ARM_NAMES = (
    "treatment_full",
    "abl_gap_lexical",
    "abl_gap_embedding",
    "abl_gap_llm",
    "abl_no_gap_prompt",
    "abl_fixed_threshold",
    "abl_plain_mmr",
    "abl_no_mmr",
    "abl_no_budget",
    "instructed_plus_filter",
)
FREEZE_HASH_FILES = (
    "configs/generation_common.yaml",
    "configs/metrics.yaml",
    "prompts/judge_relevance_v1.md",
    "prompts/classify_competency_pilot.md",
    "prompts/classify_competency_v2.md",
    "data/splits/manifest.json",
)
FREEZE_BLOBS = (
    "src/qgen/evaluation/metrics.py",
    "src/qgen/evaluation/score_sets.py",
    "scripts/score_sets.py",
)


class TreatmentError(ValueError):
    """Raised when the treatment pipeline cannot start or finish a pair."""


@dataclass
class TreatmentQuestionSet:
    pair_id: str
    arm: str
    repeat_id: int
    questions: list[str]
    dimensions: list[str]
    provenance: dict[str, Any]
    usage: dict[str, Any]
    status: str = "ok"
    error: str | None = None
    latency_s: float = 0.0
    seed: int | None = None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_arm_config(project_root: Path, arm: str) -> dict[str, Any]:
    path = Path(project_root) / "configs" / "arms" / f"{arm}.yaml"
    if not path.is_file():
        raise TreatmentError(f"Missing arm config {path}.")
    raw = load_yaml(path)
    if not isinstance(raw, dict):
        raise TreatmentError(f"{path} must be a mapping.")
    if str(raw.get("name") or "") != arm:
        raise TreatmentError(f"{path} name must be {arm}.")
    return raw


def list_arm_configs(project_root: Path) -> list[str]:
    directory = Path(project_root) / "configs" / "arms"
    found = sorted(path.stem for path in directory.glob("*.yaml"))
    missing = [name for name in ARM_NAMES if name not in found]
    if missing:
        raise TreatmentError(f"Missing arm configs: {missing}.")
    return list(ARM_NAMES)


def _manifest_ids(project_root: Path, split: str) -> list[str]:
    manifest = json.loads((Path(project_root) / "data" / "splits" / "manifest.json").read_text(encoding="utf-8"))
    return [str(row["pair_id"]) for row in manifest.get("pairs") or [] if str(row.get("split")) == split]


def assert_phase1_contracts(project_root: Path, *, split: str) -> dict[str, Any]:
    """Refuse a run whose split, generation settings, or scorers drifted from Phase 1."""
    root = Path(project_root)
    verify_splits(root / "data" / "splits")
    verify_freeze(root)
    freeze = json.loads((root / "experiments" / "BASELINE_FREEZE.json").read_text(encoding="utf-8"))
    recorded = dict(freeze.get("sha256") or {})
    for relative in FREEZE_HASH_FILES:
        actual = file_sha256(root / relative)
        expected = recorded.get(relative)
        if actual != expected:
            raise TreatmentError(
                f"{relative} hash {actual} does not match the Phase 1 freeze {expected}."
            )
    blobs = dict(freeze.get("git_blob") or {})
    for relative in FREEZE_BLOBS:
        actual = git_blob_hash(root, relative)
        expected = blobs.get(relative)
        if actual != expected:
            raise TreatmentError(
                f"{relative} git blob {actual} does not match the Phase 1 freeze {expected}."
            )
    common = load_generation_common(root)
    models = load_yaml(root / "configs" / "models.yaml")
    generation = dict(models.get("generation") or {})
    for key in ("model", "reasoning_effort", "temperature", "max_tokens"):
        if str(common.get(key)) != str(generation.get(key)):
            raise TreatmentError(f"generation_common.{key} does not match models.yaml generation.{key}.")
    pairs = load_pairs_with_llm_texts(root)
    split_ids = sorted(pairs.loc[pairs["split"].astype(str) == split, "pair_id"].astype(str).tolist())
    manifest_ids = sorted(_manifest_ids(root, split))
    if split_ids != manifest_ids:
        raise TreatmentError(f"{split} pair ids do not equal the Phase 1 manifest.")
    if split == "test":
        test_ids = sorted(_manifest_ids(root, "test"))
        if split_ids != test_ids or len(test_ids) != 200:
            raise TreatmentError("Test pair ids must equal the 200 Phase 1 test ids.")
    return {
        "split": split,
        "n_pairs": len(split_ids),
        "generation_common_sha256": recorded["configs/generation_common.yaml"],
        "metrics_sha256": recorded["configs/metrics.yaml"],
        "judge_prompt_sha256": recorded["prompts/judge_relevance_v1.md"],
        "classifier_prompt_sha256": recorded["prompts/classify_competency_v2.md"],
    }


def resolve_gap_method(project_root: Path, arm: Mapping[str, Any], *, allow_proxy: bool) -> str | None:
    raw = arm.get("gap_method")
    if raw in (None, "none"):
        return None
    if str(raw) == "selected":
        chosen = load_gap_config(project_root).get("chosen_method")
        if is_unset(chosen):
            if allow_proxy:
                return "lexical"
            raise TreatmentError("gap.chosen_method is TBD. Phase 2.3 must select the gap method first.")
        return str(chosen)
    return str(raw)


def _load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise TreatmentError(f"Missing cached profile {path}.")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TreatmentError(f"Profile {path} is not a JSON object.")
    return payload


def load_cached_profiles(project_root: Path, cv_id: str, jd_id: str) -> tuple[dict[str, Any], dict[str, Any]]:
    root = Path(project_root)
    candidate = _load_json(root / "data" / "processed" / "profiles" / "cv" / f"{cv_id}.json")
    job = _load_json(root / "data" / "processed" / "profiles" / "jd" / f"{jd_id}.json")
    return candidate, job


def gap_input_from_pair(
    pair_id: str,
    *,
    cv_text: str,
    jd_text: str,
    job_profile: Mapping[str, Any],
) -> GapInput:
    requirements = []
    for index, item in enumerate(job_profile.get("requirements") or []):
        if not isinstance(item, Mapping):
            continue
        text = str(item.get("text") or "").strip()
        if not text:
            continue
        requirements.append(
            Requirement(requirement_id=str(item.get("requirement_id") or f"r{index + 1}"), text=text)
        )
    if not requirements:
        raise TreatmentError(f"JD profile for {pair_id} has no requirements.")
    return GapInput(pair_id=pair_id, cv_text=cv_text, jd_text=jd_text, requirements=requirements, cv_compact=cv_text)


def pool_cache_path(project_root: Path, pool_id: str, pair_id: str) -> Path:
    return Path(project_root) / "data" / "processed" / "pools" / pool_id / f"{pair_id}.json"


def gap_cache_path(project_root: Path, method: str, pair_id: str) -> Path:
    return Path(project_root) / "data" / "processed" / "gap_matrices" / method / f"{pair_id}.json"


def _question_rows(pool_questions: Sequence[Any], pair_id: str) -> list[dict[str, Any]]:
    rows = []
    for index, item in enumerate(pool_questions):
        if isinstance(item, Mapping):
            text = str(item.get("text") or "").strip()
            dimension = item.get("dimension")
        else:
            text = str(getattr(item, "text", "")).strip()
            dimension = getattr(item, "dimension", None)
        rows.append(
            {
                "question_id": f"{pair_id}:{index}",
                "text": text,
                "dimension": None if dimension in (None, "") else str(dimension),
                "pool_index": index,
            }
        )
    return rows


class TreatmentPipeline:
    """Run one treatment or ablation arm for one pair."""

    def __init__(
        self,
        client: LLMClient,
        *,
        project_root: Path,
        embedder: Callable[[Sequence[str]], np.ndarray] | None = None,
        pool_generator: PoolGenerator | None = None,
        classifier: CompetencyClassifier | None = None,
    ) -> None:
        self.client = client
        self.project_root = Path(project_root)
        self.embedder = embedder
        self.pool_generator = pool_generator or PoolGenerator(client, project_root=self.project_root)
        self.classifier = classifier
        self.common = dict(load_generation_common(self.project_root))
        self.budget = CompetencyBudget.from_treatment(self.project_root)

    def _classifier(self) -> CompetencyClassifier:
        if self.classifier is not None:
            return self.classifier
        prompt, digest = load_prompt(self.project_root / "prompts" / "classify_competency_v2.md")
        metrics = load_yaml(self.project_root / "configs" / "metrics.yaml")
        batch = int((metrics.get("classifier") or {}).get("batch_size") or 8)
        self.classifier = CompetencyClassifier(
            self.client,
            prompt_template=prompt,
            prompt_hash=digest,
            batch_size=batch,
        )
        return self.classifier

    def estimate_gap(
        self,
        gap_pair: GapInput,
        method: str | None,
    ) -> dict[str, Any]:
        if method in (None, "lexical", "embedding"):
            return {"method": method, "calls": 0, "input_tokens": 0, "max_tokens": 0, "estimated_usd": 0.0}
        prompt, digest = load_gap_prompt(self.project_root)
        messages = build_gap_messages(
            prompt,
            pair_id=gap_pair.pair_id,
            prompt_hash=digest,
            cv_text=gap_pair.compact_cv(),
            requirements=gap_pair.requirements,
        )
        model = str(self.client.config.role_settings("gap").model)
        input_tokens = count_chat_tokens(model, messages)
        max_tokens = int(self.client.config.role_settings("gap").max_tokens)
        price = self.client.config.model_price(model)
        return {
            "method": method,
            "calls": 1,
            "input_tokens": input_tokens,
            "max_tokens": max_tokens,
            "estimated_usd": estimate_call_cost_usd(
                price, input_tokens=input_tokens, max_output_tokens=max_tokens
            ),
            "note": "hybrid worst case equals the LLM-only call; in-band share is unknown before the run",
        }

    def compute_gap(
        self,
        gap_pair: GapInput,
        method: str,
        *,
        dry_run: bool,
        allow_proxy: bool,
    ) -> dict[str, Any]:
        cache_path = gap_cache_path(self.project_root, method, gap_pair.pair_id)
        if cache_path.is_file():
            payload = json.loads(cache_path.read_text(encoding="utf-8"))
            payload["cache_hit"] = True
            return payload
        config = load_gap_config(self.project_root)
        if dry_run:
            matrix = LexicalGap(config).compute(gap_pair)
            payload = matrix.model_dump()
            payload["cache_hit"] = False
            payload["dry_run_proxy"] = method != "lexical"
            payload["estimate_method"] = method
            return payload
        llm = None
        if method in {"llm", "hybrid"}:
            prompt, digest = load_gap_prompt(self.project_root)
            llm = LlmGap(self.client, prompt, digest)
        encoder = None
        if method == "embedding":
            from qgen.gap.embedding import load_sentence_encoder

            encoder = load_sentence_encoder(str((config.get("embedding") or {}).get("model")))
        computer = make_computer(method, config, llm=llm, encoder=encoder)
        matrix = computer.compute(gap_pair)
        payload = matrix.model_dump()
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        payload["cache_hit"] = False
        payload["dry_run_proxy"] = False
        return payload

    def generate(
        self,
        pair: Mapping[str, Any],
        arm_name: str,
        repeat_id: int,
        *,
        dry_run: bool,
        allow_proxy: bool = False,
    ) -> TreatmentQuestionSet:
        started = time.perf_counter()
        arm = load_arm_config(self.project_root, arm_name)
        pair_id = str(pair["pair_id"])
        seed = int((self.common.get("seed_policy") or {}).get("base_seed") or 42) + int(repeat_id)
        candidate, job = load_cached_profiles(self.project_root, str(pair["cv_id"]), str(pair["jd_id"]))
        method = resolve_gap_method(self.project_root, arm, allow_proxy=allow_proxy or dry_run)
        gap_payload = None
        gap_estimate = {"method": method, "calls": 0, "input_tokens": 0, "max_tokens": 0, "estimated_usd": 0.0}
        if method is not None:
            gap_pair = gap_input_from_pair(
                pair_id,
                cv_text=str(pair["cv_text_llm"]),
                jd_text=str(pair["jd_text_llm"]),
                job_profile=job,
            )
            gap_estimate = self.estimate_gap(gap_pair, None if dry_run and method != "lexical" else method)
            if dry_run and str(arm.get("gap_method")) == "selected":
                gap_estimate = {
                    "lexical_proxy": self.estimate_gap(gap_pair, "lexical"),
                    "llm_upper": self.estimate_gap(gap_pair, "llm"),
                    "hybrid_upper": self.estimate_gap(gap_pair, "hybrid"),
                    "chosen_method": "TBD",
                }
            gap_payload = self.compute_gap(gap_pair, method if method != "selected" else "lexical", dry_run=dry_run, allow_proxy=True)
        variant = str(arm["pool_variant"])
        pool_id = str(arm.get("pool_id") or variant)
        if dry_run:
            estimate = self.pool_generator.estimate(
                pair_id=pair_id,
                variant=variant,
                candidate_profile=candidate,
                job_profile=job,
                gap_matrix=gap_payload,
                cv_text=str(pair["cv_text_llm"]),
                jd_text=str(pair["jd_text_llm"]),
            )
            _, total = pool_targets(self.project_root, variant)
            classifier_estimate = None
            if bool(arm.get("classify_unlabelled")):
                classifier_estimate = {
                    "calls": int(np.ceil(total / 8.0)),
                    "note": "upper bound of classifier batches for unlabelled instructed questions",
                }
            return TreatmentQuestionSet(
                pair_id=pair_id,
                arm=arm_name,
                repeat_id=int(repeat_id),
                questions=[],
                dimensions=[],
                provenance={
                    "profiles_cached": True,
                    "extraction_calls": 0,
                    "gap": gap_payload,
                    "gap_estimate": gap_estimate,
                    "pool_estimate": estimate,
                    "classifier_estimate": classifier_estimate,
                    "filter_rejection_rates": "TBD",
                    "parse_rate": "TBD",
                },
                usage={
                    "generation": estimate,
                    "extraction": {"calls": 0, "estimated_usd": 0.0, "cache": "profiles"},
                    "gap": gap_estimate,
                },
                status="dry_run",
                latency_s=time.perf_counter() - started,
                seed=seed,
            )
        self._require_live_ready(arm)
        cache_path = pool_cache_path(self.project_root, pool_id, pair_id)
        if cache_path.is_file():
            pool_payload = json.loads(cache_path.read_text(encoding="utf-8"))
            questions = list(pool_payload.get("questions") or [])
            pool_status = str(pool_payload.get("status") or "ok")
            pool_usage = dict(pool_payload.get("usage") or {})
            shortfalls = dict(pool_payload.get("shortfalls") or {})
            attempts = int(pool_payload.get("attempts") or 0)
        else:
            pool = self.pool_generator.generate(
                pair_id=pair_id,
                variant=variant,
                repeat_id=int(repeat_id),
                candidate_profile=candidate,
                job_profile=job,
                gap_matrix=gap_payload,
                cv_text=str(pair["cv_text_llm"]),
                jd_text=str(pair["jd_text_llm"]),
            )
            questions = _question_rows(pool.questions, pair_id)
            pool_status = pool.status
            pool_usage = dict(pool.usage)
            shortfalls = dict(pool.shortfalls)
            attempts = int(pool.attempts)
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(
                json.dumps(
                    {
                        "pair_id": pair_id,
                        "pool_id": pool_id,
                        "variant": variant,
                        "questions": questions,
                        "status": pool_status,
                        "shortfalls": shortfalls,
                        "attempts": attempts,
                        "usage": pool_usage,
                    },
                    indent=2,
                    ensure_ascii=False,
                )
                + "\n",
                encoding="utf-8",
            )
        labelled = self._label_if_needed(questions, pair, arm)
        budget_log = None
        working = list(labelled)
        if bool(arm.get("budget")):
            grouped = allocate(working, self.budget)
            budget_log = {
                dimension: [item.as_dict() for item in grouped[dimension]]
                for dimension in self.budget.dimensions
            }
            short = {
                dimension: max(0, self.budget.quota(dimension) - len(grouped[dimension]))
                for dimension in self.budget.dimensions
            }
            if any(short.values()):
                budget_log["shortfalls"] = short
        accepted, rejected, filter_rates = self._filter(working, arm)
        selected, selection_log = self._select(accepted, pair, arm, candidate, job)
        status = "ok" if len(selected) == int(self.common["n_questions"]) else "shortfall"
        return TreatmentQuestionSet(
            pair_id=pair_id,
            arm=arm_name,
            repeat_id=int(repeat_id),
            questions=[str(item["text"]) for item in selected],
            dimensions=[str(item.get("dimension") or "") for item in selected],
            provenance={
                "profiles_cached": True,
                "gap": gap_payload,
                "pool": questions,
                "pool_status": pool_status,
                "pool_shortfalls": shortfalls,
                "pool_attempts": attempts,
                "budget": budget_log,
                "accepted": accepted,
                "rejected": rejected,
                "filter_rejection_rates": filter_rates,
                "selection_log": selection_log,
            },
            usage={"generation": pool_usage, "extraction": {"calls": 0, "cache": "profiles"}},
            status=status,
            latency_s=time.perf_counter() - started,
            seed=seed,
        )

    def _require_live_ready(self, arm: Mapping[str, Any]) -> None:
        if str(arm.get("gap_method")) == "selected" and is_unset(load_gap_config(self.project_root).get("chosen_method")):
            raise TreatmentError("Live treatment_full needs gap.chosen_method.")
        if bool(arm.get("filter")):
            require_fitted_thresholds(load_thresholds(self.project_root))
        selection = str(arm.get("selection") or "")
        if selection in {"mmr", "competency_weighted_mmr"}:
            treatment = load_yaml(self.project_root / "configs" / "treatment.yaml")
            block = dict(treatment.get("selection") or {})
            if is_unset(block.get("lambda")):
                raise TreatmentError("Live MMR selection needs a tuned selection.lambda.")
            winners_missing = is_unset(block.get("weight_set")) or is_unset(block.get("selector"))
            if (
                selection == "competency_weighted_mmr"
                and str(arm.get("weight_set")) == "selected"
                and winners_missing
            ):
                raise TreatmentError("Live competency-weighted MMR needs tuned selection winners.")

    def _label_if_needed(
        self,
        questions: list[dict[str, Any]],
        pair: Mapping[str, Any],
        arm: Mapping[str, Any],
    ) -> list[dict[str, Any]]:
        if not bool(arm.get("classify_unlabelled")):
            return questions
        payload = [
            {"id": item["question_id"], "text": item["text"], "pair_id": pair["pair_id"]}
            for item in questions
        ]
        labelled = self._classifier().classify(payload, jd_text=str(pair["jd_text_llm"]))
        by_id = {str(item["id"]): item.get("competency") for item in labelled}
        rows = []
        for item in questions:
            dimension = by_id.get(item["question_id"])
            if dimension not in DIMENSIONS:
                raise TreatmentError(f"Classifier omitted a competency for {item['question_id']}.")
            rows.append({**item, "dimension": dimension})
        return rows

    def _filter(
        self,
        questions: Sequence[Mapping[str, Any]],
        arm: Mapping[str, Any],
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
        if not bool(arm.get("filter")):
            kept = [dict(item) for item in questions]
            return kept, [], {dimension: 0.0 for dimension in DIMENSIONS}
        fitted = require_fitted_thresholds(load_thresholds(self.project_root))
        if self.embedder is None:
            from qgen.data.pairs import make_embedder

            model_name = filter_model_name(self.project_root)

            def encode(texts: Sequence[str]) -> np.ndarray:
                return make_embedder(model_name, project_root=self.project_root).encode(list(texts))

            embedder = encode
        else:
            embedder = self.embedder
        cache = EmbeddingCache(
            self.project_root / ".cache" / "embeddings" / "filter",
            embedder,
            model_name=filter_model_name(self.project_root),
        )
        mode = str(arm.get("filter_mode") or "adaptive")
        filt = RedundancyFilter(
            cache,
            mode=mode,
            global_tau=float(fitted["global_tau"]),
            tau_by_dimension=fitted["adaptive"],
        )
        result = filt.filter(questions)
        rates = {}
        for dimension in DIMENSIONS:
            total = sum(1 for item in questions if str(item.get("dimension")) == dimension)
            rejected = sum(1 for item in result["rejected"] if str(item.get("dimension")) == dimension)
            rates[dimension] = None if total == 0 else rejected / total
        return list(result["accepted"]), list(result["rejected"]), rates

    def _select(
        self,
        accepted: Sequence[Mapping[str, Any]],
        pair: Mapping[str, Any],
        arm: Mapping[str, Any],
        candidate: Mapping[str, Any],
        job: Mapping[str, Any],
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        n_final = int(self.common["n_questions"])
        selection = str(arm.get("selection") or "")
        if selection == "first_n":
            chosen = [dict(item) for item in accepted[:n_final]]
            log = [
                {
                    "question_id": item.get("question_id"),
                    "selected": index < n_final,
                    "reason": "first_n" if index < n_final else "after_n",
                }
                for index, item in enumerate(accepted)
            ]
            return chosen, log
        if self.embedder is None:
            from qgen.data.pairs import make_embedder

            model_name = filter_model_name(self.project_root)
            raw = make_embedder(model_name, project_root=self.project_root)

            def encode(texts: Sequence[str]) -> np.ndarray:
                return raw.encode(list(texts))

        else:
            encode = self.embedder
        texts = [str(item["text"]) for item in accepted] + [str(pair["jd_text_llm"]), str(pair["cv_text_llm"])]
        vectors = np.asarray(encode(texts), dtype=float)
        embeddings = {
            str(item["question_id"]): vectors[index] for index, item in enumerate(accepted)
        }
        jd_embedding = vectors[len(accepted)]
        cv_embedding = vectors[len(accepted) + 1]
        selector_name = {
            "greedy_budget": "greedy_budget",
            "mmr": "mmr",
            "competency_weighted_mmr": "competency_weighted_mmr",
        }.get(selection)
        if selector_name is None:
            raise TreatmentError(f"Unknown selection {selection!r}.")
        weight_set = arm.get("weight_set")
        if str(weight_set) == "selected":
            weight_set = None
        selector = selector_from_config(
            self.project_root,
            name=selector_name,
            weight_set=None if weight_set in (None, "selected") else str(weight_set),
            enforce_budget=bool(arm.get("enforce_budget", True)),
        )
        try:
            result = selector.select(
                accepted,
                budget=self.budget,
                embeddings=embeddings,
                jd_embedding=jd_embedding,
                cv_embedding=cv_embedding,
            )
        except SelectionError as exc:
            raise TreatmentError(str(exc)) from exc
        return list(result.selected), list(result.log)


def select_pairs(
    project_root: Path,
    *,
    split: str,
    limit: int | None,
) -> list[dict[str, Any]]:
    pairs = load_pairs_with_llm_texts(project_root)
    frame = pairs[pairs["split"].astype(str) == split].sort_values("pair_id")
    if limit is not None:
        frame = frame.head(int(limit))
    return frame.to_dict(orient="records")


def summarise_dry_run(sets: Sequence[TreatmentQuestionSet]) -> dict[str, Any]:
    generation_calls = 0
    generation_in = 0
    generation_out = 0
    generation_usd = 0.0
    gap_llm_usd = 0.0
    gap_llm_calls = 0
    gap_llm_in = 0
    classifier_calls = 0
    latencies = []
    pool_max_tokens = []
    for item in sets:
        usage = item.usage
        generation = dict(usage.get("generation") or {})
        generation_calls += int(generation.get("calls") or 0)
        generation_in += int(generation.get("input_tokens") or 0)
        generation_out += int(generation.get("max_tokens") or 0)
        generation_usd += float(generation.get("estimated_usd") or 0.0)
        pool_max_tokens.append(int(generation.get("max_tokens") or 0))
        gap = usage.get("gap") or {}
        llm_upper = gap.get("llm_upper") if isinstance(gap, Mapping) and "llm_upper" in gap else gap
        if isinstance(llm_upper, Mapping):
            gap_llm_calls += int(llm_upper.get("calls") or 0)
            gap_llm_in += int(llm_upper.get("input_tokens") or 0)
            gap_llm_usd += float(llm_upper.get("estimated_usd") or 0.0)
        classifier = (item.provenance or {}).get("classifier_estimate") or {}
        classifier_calls += int(classifier.get("calls") or 0)
        latencies.append(float(item.latency_s))
    n = max(len(sets), 1)
    return {
        "n_sets": len(sets),
        "generation_calls": generation_calls,
        "generation_input_tokens": generation_in,
        "generation_output_upper": generation_out,
        "generation_usd": generation_usd,
        "generation_usd_per_pair": generation_usd / n,
        "extraction_calls": 0,
        "extraction_usd": 0.0,
        "gap_llm_upper_calls": gap_llm_calls,
        "gap_llm_upper_input_tokens": gap_llm_in,
        "gap_llm_upper_usd": gap_llm_usd,
        "classifier_calls_upper": classifier_calls,
        "pool_max_tokens": pool_max_tokens[0] if pool_max_tokens else None,
        "mean_dry_run_latency_s": float(sum(latencies) / n),
        "parse_rate": "TBD",
        "pool_sizes": "TBD",
        "shortfalls": "TBD",
        "regeneration_rate": "TBD",
        "p95_output_tokens": "TBD",
        "filter_rejection_rates": "TBD",
        "live_metrics_note": "Parse rate, pool sizes, shortfalls, regeneration, p95 output, and filter rejection rates need an approved live pilot.",
    }
