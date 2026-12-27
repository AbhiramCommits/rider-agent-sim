"""End-to-end fidelity evaluation orchestrator.

Flow per run:

1. Load personas + real trips; generate the counterfactual offer grid.
2. For each ablation config, run the agent policy over every offer and save
   a decision trace to ``data/processed/traces/<run_id>/<config>.parquet``.
3. Compute, per config: discriminator AUC (+ bootstrap CI), calibration
   Brier, KS marginals (Bonferroni), surge elasticity vs the literature
   range, and cost per 1k decisions.
4. Pairwise permutation tests of AUC differences across configs.
5. Render ``reports/fidelity_<run_id>.md`` plus matplotlib figures.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import json
import os
import time
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from rich.console import Console

from rider_sim.agent.llm import (
    CALL_COSTS,
    DEFAULT_OPENAI_MODEL,
    LLMBackend,
    LLMClient,
    resolve_backend,
)
from rider_sim.agent.memory import RiderMemory
from rider_sim.agent.policy import (
    LLMRiderAgent,
    LogitRiderAgent,
    RandomRiderAgent,
    RiderAgent,
    fit_logit_model,
)
from rider_sim.agent.tools import ToolRegistry
from rider_sim.config import (
    LLM_CACHE_DB,
    PERSONAS_PATH,
    REPORTS_DIR,
    RIDER_AGENT_PROMPT_V1,
    RIDER_AGENT_PROMPT_V2,
    TRIPS_PATH,
)
from rider_sim.eval.ablations import (
    DEMOGRAPHIC_FIELDS,
    AblationConfig,
    cost_per_1k,
    permutation_matrix,
    select_configs,
    summary_row,
)
from rider_sim.eval.backends import OfflineBackend
from rider_sim.eval.calibration import run_calibration
from rider_sim.eval.discriminator import (
    real_events,
    run_discriminator,
    sequence_features,
    sim_events,
)
from rider_sim.eval.distributions import run_distribution_tests
from rider_sim.eval.mechanism import surge_elasticity
from rider_sim.eval.offers import EvalOffer, generate_offers
from rider_sim.eval.report import render_report
from rider_sim.eval.traces import save_trace
from rider_sim.personas import RiderPersona, load_personas

console = Console()

# Riders decided at the same time. One rider's offers stay in order, because
# each decision goes into that rider's memory.
PARALLEL_RIDERS = int(os.getenv("RIDER_SIM_PARALLEL_RIDERS", "32"))


def resolve_eval_backend(provider: str) -> LLMBackend:
    """Resolve the LLM backend for a run; fall back to the offline backend."""
    load_dotenv()
    if provider in ("anthropic", "openai"):
        return resolve_backend(provider)
    if provider == "offline":
        return OfflineBackend()
    if os.getenv("ANTHROPIC_API_KEY"):
        return resolve_backend("anthropic")
    if os.getenv("OPENAI_API_KEY"):
        return resolve_backend("openai")
    console.log(
        "[yellow]no LLM API key found; using the deterministic offline backend "
        "(pipeline validation only, not a scientific LLM result)[/yellow]"
    )
    return OfflineBackend()


def _persona_payload(persona: RiderPersona, persona_mode: str) -> dict[str, Any] | None:
    if persona_mode == "full":
        return None
    return {key: value for key, value in persona.model_dump().items() if key in DEMOGRAPHIC_FIELDS}


def _llm_accept_probability(action: str, confidence: float) -> float:
    return confidence if action == "accept" else 1.0 - confidence


def _make_agent(
    config: AblationConfig,
    persona: RiderPersona,
    backend: LLMBackend,
    client: LLMClient | None,
    seed: int,
    shared_logit_model: Any | None = None,
) -> RiderAgent:
    rider_seed = seed + persona.rider_id
    if config.kind == "logit":
        return LogitRiderAgent(persona=persona, seed=rider_seed, model=shared_logit_model)
    if config.kind == "random":
        return RandomRiderAgent(seed=rider_seed)
    assert client is not None
    memory = RiderMemory(rider_id=persona.rider_id)
    return LLMRiderAgent(
        persona=persona,
        memory=memory,
        client=client,
        provider=backend.name,
        seed=rider_seed,
        prompt_path=RIDER_AGENT_PROMPT_V2 if config.prompt == "v2" else RIDER_AGENT_PROMPT_V1,
        memory_k=5 if config.use_memory else 0,
        tools=None if config.use_tools else ToolRegistry([]),
        persona_payload=_persona_payload(persona, config.persona_mode),
    )


def run_config(
    config: AblationConfig,
    offers: pd.DataFrame,
    personas: dict[int, RiderPersona],
    backend: LLMBackend,
    seed: int,
    run_id: str,
    cache_db: Path | None,
    trips_path: Path,
    loop: asyncio.Runner,
) -> tuple[pd.DataFrame, float, list[float]]:
    """Run one config over all offers; return (trace, total_cost_usd, latencies).

    All configs share ``loop``, because the provider's HTTP client is tied to
    the event loop it was first used on.
    """
    client: LLMClient | None = (
        LLMClient(backend=backend, cache_db=cache_db, max_concurrency=PARALLEL_RIDERS)
        if config.kind == "llm"
        else None
    )
    shared_logit_model = fit_logit_model(trips_path, seed)[0] if config.kind == "logit" else None

    async def run_rider(
        rider_id: int, rider_offers: pd.DataFrame
    ) -> tuple[list[dict[str, object]], list[float]]:
        rows: list[dict[str, object]] = []
        latencies: list[float] = []
        persona = personas[rider_id]
        agent = _make_agent(config, persona, backend, client, seed, shared_logit_model)
        for offer_record in rider_offers.to_dict("records"):
            offer = EvalOffer(
                rider_id=int(offer_record["rider_id"]),
                offer_id=str(offer_record["offer_id"]),
                origin_zone=int(offer_record["origin_zone"]),
                dest_zone=int(offer_record["dest_zone"]),
                purpose=str(offer_record["purpose"]),
                quoted_fare=float(offer_record["quoted_fare"]),
                surge=float(offer_record["surge"]),
                eta_min=float(offer_record["eta_min"]),
                eta_framing=str(offer_record["eta_framing"]),
                discount_pct=float(offer_record["discount_pct"]),
                time_of_day=str(offer_record["time_of_day"]),
                weather=str(offer_record["weather"]),
                transit_alt_minutes=float(offer_record["transit_alt_minutes"]),
                price_mult=float(offer_record["price_mult"]),
                surge_mult=float(offer_record["surge_mult"]),
                is_base=bool(offer_record["is_base"]),
                reject_counterfactual=bool(offer_record["reject_counterfactual"]),
            ).to_ride_offer()
            call_costs: list[float] = []
            CALL_COSTS.set(call_costs)
            started = time.perf_counter()
            parse_ok = True
            if isinstance(agent, LLMRiderAgent):
                decision = await agent.decide_async(offer)
                parse_ok = bool(agent.decisions[-1]["parse_ok"])
            else:
                decision = agent.decide(offer)
            latencies.append(time.perf_counter() - started)
            if isinstance(agent, LogitRiderAgent):
                p_accept = agent.accept_probability(offer)
            elif isinstance(agent, RandomRiderAgent):
                p_accept = 1.0 / 4.0
            else:
                p_accept = _llm_accept_probability(decision.action, decision.confidence)
            rows.append(
                {
                    "run_id": run_id,
                    "config": config.name,
                    "rider_id": int(offer_record["rider_id"]),
                    "offer_id": str(offer_record["offer_id"]),
                    "origin_zone": int(offer_record["origin_zone"]),
                    "dest_zone": int(offer_record["dest_zone"]),
                    "purpose": str(offer_record["purpose"]),
                    "pickup_hour": int(offer_record["pickup_hour"]),
                    "quoted_fare": float(offer_record["quoted_fare"]),
                    "surge": float(offer_record["surge"]),
                    "eta_min": float(offer_record["eta_min"]),
                    "eta_framing": str(offer_record["eta_framing"]),
                    "discount_pct": float(offer_record["discount_pct"]),
                    "time_of_day": str(offer_record["time_of_day"]),
                    "weather": str(offer_record["weather"]),
                    "transit_alt_minutes": float(offer_record["transit_alt_minutes"]),
                    "price_mult": float(offer_record["price_mult"]),
                    "surge_mult": float(offer_record["surge_mult"]),
                    "is_base": bool(offer_record["is_base"]),
                    "reject_counterfactual": bool(offer_record["reject_counterfactual"]),
                    "action": decision.action,
                    "accepted": int(decision.action == "accept"),
                    "confidence": decision.confidence,
                    "reservation_fare": decision.reservation_fare,
                    "p_accept": p_accept,
                    "price_sensitivity": persona.price_sensitivity,
                    "wait_tolerance_minutes": persona.wait_tolerance_minutes,
                    "has_transit_alternative": persona.has_transit_alternative,
                    "income_bracket": persona.income_bracket,
                    "loyalty_tier": persona.loyalty_tier,
                    "cost_usd": sum(call_costs),
                    "parse_ok": parse_ok,
                    "tool_calls": len(decision.tools_called),
                    "prompt_version": (
                        "rider_agent.v1"
                        if config.kind == "llm" and config.prompt == "v1"
                        else "rider_agent.v2"
                        if config.kind == "llm"
                        else ""
                    ),
                }
            )
        return rows, latencies

    async def run_all() -> list[tuple[list[dict[str, object]], list[float]]]:
        slots = asyncio.Semaphore(PARALLEL_RIDERS)

        async def limited(
            rider_id: int, group: pd.DataFrame
        ) -> tuple[list[dict[str, object]], list[float]]:
            async with slots:
                return await run_rider(rider_id, group)

        return await asyncio.gather(
            *(
                limited(int(cast(int, rider_id)), group)
                for rider_id, group in offers.groupby("rider_id", sort=True)
            )
        )

    results = loop.run(run_all())
    rows = [row for rider_rows, _ in results for row in rider_rows]
    latencies = [value for _, rider_latencies in results for value in rider_latencies]
    trace = pd.DataFrame(rows)
    save_trace(run_id, config.name, rows)
    if client is not None:
        client.report_cache_stats()
    return trace, client.cost_usd if client is not None else 0.0, latencies


def run_evaluation(
    run_id: str | None = None,
    ablations: str = "all",
    n_riders: int = 40,
    offers_per_rider: int = 2,
    seed: int = 7,
    provider: str = "auto",
    trips_path: Path = TRIPS_PATH,
    personas_path: Path = PERSONAS_PATH,
    cache_db: Path | None = LLM_CACHE_DB,
    n_bootstrap: int = 500,
    n_permutations: int = 200,
) -> Path:
    """Run the full fidelity evaluation; returns the report path."""
    run_id = run_id or dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    trips = pd.read_parquet(trips_path)
    personas = {p.rider_id: p for p in load_personas(personas_path)}
    offers = generate_offers(trips, n_riders=n_riders, trips_per_rider=offers_per_rider, seed=seed)
    rng = np.random.default_rng(seed)
    market_fares = trips["fare_paid"].to_numpy(dtype=float)
    events = real_events(trips)
    n_sim_riders = int(offers["rider_id"].nunique())
    real_rider_ids = rng.choice(
        events["rider_id"].unique(),
        size=min(n_sim_riders, len(events["rider_id"].unique())),
        replace=False,
    )
    real_feats = sequence_features(
        events[events["rider_id"].isin(real_rider_ids)], market_fares, seed
    )

    backend = resolve_eval_backend(provider)
    configs = select_configs(ablations)
    metrics_by_config: dict[str, dict[str, Any]] = {}
    costs: dict[str, float] = {}
    traces: dict[str, pd.DataFrame] = {}
    latencies: dict[str, list[float]] = {}
    scores: dict[str, tuple[list[float], list[float]]] = {}

    with asyncio.Runner() as loop:
        for config in configs:
            console.log(f"[bold]running config[/bold] {config.name} (backend={backend.name})")
            traces[config.name], costs[config.name], latencies[config.name] = run_config(
                config, offers, personas, backend, seed, run_id, cache_db, trips_path, loop
            )

    for config in configs:
        trace = traces[config.name]
        sim_feats = sequence_features(sim_events(trace), market_fares, seed)
        discriminator = run_discriminator(real_feats, sim_feats, seed=seed, n_bootstrap=n_bootstrap)
        metrics_by_config[config.name] = {
            "discriminator": discriminator,
            "calibration": run_calibration(trace),
            "distributions": run_distribution_tests(trace, events, seed=seed),
            "mechanism": surge_elasticity(trace, n_bootstrap=n_bootstrap, seed=seed),
        }
        scores[config.name] = (
            cast(list[float], discriminator["oof_real_scores"]),
            cast(list[float], discriminator["oof_sim_scores"]),
        )

    table = {
        name: summary_row(metrics_by_config[name], len(traces[name]), costs[name])
        for name in metrics_by_config
    }
    perms = permutation_matrix(scores, n_permutations=n_permutations, seed=seed)
    _write_metrics_json(
        run_id=run_id,
        provider=backend.name,
        seed=seed,
        metrics=metrics_by_config,
        traces=traces,
        costs=costs,
        latencies=latencies,
    )
    return render_report(
        run_id=run_id,
        provider=backend.name,
        table=table,
        metrics=metrics_by_config,
        traces=traces,
        permutations=perms,
        offers=offers,
        real_events=events,
        seed=seed,
    )


def accept_rate_by_offer(trace: pd.DataFrame) -> dict[str, float]:
    """Accept rate on the real trips as taken, and on each changed version of them.

    The first number is the only one with a real answer: every one of those
    trips was taken, so a perfect copy of the riders would score 1.0.
    """
    rates = {"as_taken": float(trace.loc[trace["is_base"], "accepted"].mean())}
    changed = trace[~trace["is_base"]]
    for (price, surge), group in changed.groupby(["price_mult", "surge_mult"]):
        rates[f"price_x{price}_surge_x{surge}"] = float(group["accepted"].mean())
    return rates


def _write_metrics_json(
    run_id: str,
    provider: str,
    seed: int,
    metrics: dict[str, dict[str, Any]],
    traces: dict[str, pd.DataFrame],
    costs: dict[str, float],
    latencies: dict[str, list[float]],
) -> Path:
    """Write the machine-readable summary to reports/metrics.json."""
    rows: dict[str, Any] = {}
    reference = metrics.get("full")
    for name, config_metrics in metrics.items():
        discriminator = config_metrics["discriminator"]
        calibration = config_metrics["calibration"]
        distributions = config_metrics["distributions"]
        mechanism = config_metrics["mechanism"]
        auc = discriminator["auc"]
        auc_ci = discriminator["auc_ci"]
        config_latency = np.asarray(latencies[name])
        n_decisions = len(traces[name])
        row: dict[str, Any] = {
            "n_decisions": n_decisions,
            "discriminator_auc": auc,
            "auc_ci_low": auc_ci[0],
            "auc_ci_high": auc_ci[1],
            "brier": calibration["brier"],
            "brier_by_segment": calibration.get("brier_by_segment", {}),
            "ks_passed": distributions["n_passed"],
            "ks_marginals": {
                marginal: {
                    "statistic": distributions[marginal]["statistic"],
                    "p_value": distributions[marginal]["p_value"],
                    "passed": distributions[marginal]["passed"],
                }
                for marginal in (
                    "accepted_fare",
                    "accepted_wait",
                    "accept_rate_by_hour",
                    "purpose_mix",
                )
            },
            "elasticity": mechanism["elasticity"],
            "elasticity_ci_low": mechanism["elasticity_ci"][0],
            "elasticity_ci_high": mechanism["elasticity_ci"][1],
            "elasticity_sign": (
                "negative"
                if np.isfinite(mechanism["elasticity"]) and mechanism["elasticity"] < 0
                else "non_negative"
            ),
            "elasticity_verdict": mechanism["verdict"],
            "accept_rate_by_offer": accept_rate_by_offer(traces[name]),
            "unparsed_decisions": int((~traces[name]["parse_ok"]).sum()),
            "tool_calls_per_decision": float(traces[name]["tool_calls"].mean()),
            "cost_usd": costs[name],
            "cost_per_1k": cost_per_1k(costs[name], n_decisions),
            "latency_p50": float(np.percentile(config_latency, 50)),
            "latency_p95": float(np.percentile(config_latency, 95)),
        }
        if reference is not None and name != "full":
            row["auc_delta_vs_full"] = auc - reference["discriminator"]["auc"]
            row["brier_delta_vs_full"] = calibration["brier"] - reference["calibration"]["brier"]
        rows[name] = row
    payload: dict[str, Any] = {
        "run_id": run_id,
        "provider": provider,
        "model": DEFAULT_OPENAI_MODEL if provider == "openai" else None,
        "seed": seed,
        "configs": rows,
    }
    text = json.dumps(payload, indent=2, default=str)
    path = REPORTS_DIR / "metrics.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    (REPORTS_DIR / f"metrics_{run_id}.json").write_text(text)
    return path
