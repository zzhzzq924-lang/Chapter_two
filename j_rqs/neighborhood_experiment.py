"""Single-round neighbourhood-search experiment interface."""

from __future__ import annotations

import time
from dataclasses import dataclass

from .decision_associations import DecisionAssociations, analyze_decision_associations
from .knowledge_neighborhoods import (
    FusionWeights,
    NeighborhoodSelection,
    select_neighborhood,
)
from .process_knowledge_graph import ProcessKnowledgeGraph
from .recovery_local_repair import LocalRepairResult, repair_neighborhood
from .recovery_model import RecoveryInstance, RecoverySolution
from .recovery_solver import RecoverySolverConfig
from .recovery_validation import validate_recovery_solution


@dataclass(frozen=True, slots=True)
class SingleRoundResult:
    instance_id: str
    neighborhood_type: str
    selection: NeighborhoodSelection
    associations: DecisionAssociations
    repair: LocalRepairResult
    selection_seconds: float

    def to_dict(self) -> dict:
        return {
            "instance_id": self.instance_id,
            "neighborhood_type": self.neighborhood_type,
            "current_makespan": self.repair.previous_makespan,
            "current_recovery_count": self.repair.previous_recovery_count,
            "selected_jobs": list(self.selection.selected_jobs),
            "selection_reasons": list(self.selection.reasons),
            "scores": [
                {
                    "job_id": row.job_id,
                    "critical_path": row.critical_path,
                    "bottleneck": row.bottleneck,
                    "qualification_sharing": row.qualification_sharing,
                    "recovery_budget": row.recovery_budget,
                    "route_flexibility": row.route_flexibility,
                    "fusion": row.fusion,
                    "reasons": list(row.reasons),
                }
                for row in self.selection.scores
            ],
            "association_analysis": self.associations.to_dict(),
            "repair": self.repair.to_dict(),
            "repair_status": self.repair.outcome.status,
            "repair_makespan_optimal": self.repair.outcome.makespan_optimal,
            "repair_recovery_count_optimal": (
                self.repair.outcome.recovery_count_optimal
            ),
            "repair_wall_time_s": round(self.repair.outcome.wall_time_s, 6),
            "selection_wall_time_s": round(self.selection_seconds, 6),
            "validation_ok": not self.repair.validation_issues,
        }


def run_single_neighborhood(
    instance: RecoveryInstance,
    incumbent: RecoverySolution,
    graph: ProcessKnowledgeGraph | None,
    neighborhood_type: str,
    size: int,
    repair_time_limit_s: float,
    seed: int = 0,
    weights: FusionWeights | None = None,
    config: RecoverySolverConfig | None = None,
) -> SingleRoundResult:
    selection_started = time.perf_counter()
    associations = analyze_decision_associations(instance, incumbent, graph)
    selection = select_neighborhood(
        neighborhood_type, instance, incumbent, associations,
        size=size, seed=seed, weights=weights,
    )
    selection_seconds = time.perf_counter() - selection_started
    solver_config = config or RecoverySolverConfig(
        workers=1, random_seed=seed,
        time_limit_s=float(repair_time_limit_s),
    )
    repair = repair_neighborhood(
        instance, incumbent, selection.selected_jobs, solver_config
    )
    return SingleRoundResult(
        instance_id=instance.instance_id,
        neighborhood_type=neighborhood_type,
        selection=selection,
        associations=associations,
        repair=repair,
        selection_seconds=selection_seconds,
    )


def single_round_payload(
    instance: RecoveryInstance,
    result: SingleRoundResult,
) -> dict:
    payload = result.to_dict()
    payload["validation_ok"] = not (
        validate_recovery_solution(instance, result.repair.solution)
        or result.repair.validation_issues
    )
    return payload
