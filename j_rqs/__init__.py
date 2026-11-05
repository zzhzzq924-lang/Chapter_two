"""J-RQS: static IPPS-I with shared qualifications and recovery limits.

The canonical model for the current thesis stage is the unit-cost qualification
recovery model exported from :mod:`j_rqs.recovery_model` and solved by
:mod:`j_rqs.recovery_solver`.  The older heterogeneous-cost model remains
exported for historical experiments and compatibility.

This package is intentionally independent of any historical repository:
it neither imports nor modifies the chapter-2 static FJSP core, and it does not
touch the machine-breakdown rescheduling repository.

Conventions
-----------
* machine ids are **1-based** and contiguous ``1..num_machines`` so that the
  projection to the rescheduling environment (which is 1-based) is the identity.
* processing times, qualification costs and the budget are **non-negative
  integers** (exact arithmetic, no floating point tolerance needed).
* a recipe is a *process requirement* (family + feature class), not a machine
  type: ``recipe.family`` is the required process family and
  ``recipe.feature_class`` is the required feature/precision class.
* physical compatibility is a **derived** property:
  machine k is physically compatible with recipe r iff
  ``r.family in k.capable_families`` and
  ``r.feature_class in k.supported_feature_classes``.
  Paying a qualification cost can never make an incompatible machine usable.
"""

from .model import (
    CapabilitySet,
    IppsInstance,
    Job,
    JointSolution,
    Machine,
    Operation,
    Recipe,
    Route,
    SolutionViolation,
    evaluate_joint_solution,
    format_operation_key,
    validate_joint_solution,
)
from .recovery_model import (
    ProcessCategory,
    RecoveryCapabilityState,
    RecoveryInstance,
    RecoveryJob,
    RecoveryMachine,
    RecoveryOperation,
    RecoveryRoute,
    RecoverySolution,
    RecoveryViolation,
)
from .recovery_output import build_result_payload, write_result_csv, write_result_json
from .recovery_solver import (
    RecoveryScenario,
    RecoverySolverConfig,
    RecoverySolveOutcome,
    solve_recovery_instance,
)
from .recovery_validation import (
    recompute_recovery_metrics,
    validate_recovery_solution,
)
from .process_knowledge_graph import (
    FeatureDemand,
    JobDemand,
    MethodSpec,
    ProcessKnowledgeGraph,
    ProcessRuleSet,
    QualificationSpec,
)
from .route_reasoning import (
    CandidateOperation,
    MachineOption,
    RouteCandidate,
    RouteGenerationResult,
    build_recovery_instance_from_candidates,
    deduplicate_candidates,
    generate_candidate_routes,
    generate_candidate_routes_rule_baseline,
)
from .decision_associations import (
    DecisionAssociations,
    analyze_decision_associations,
)
from .knowledge_neighborhoods import (
    FusionWeights,
    JobAssociationScore,
    NeighborhoodSelection,
    select_neighborhood,
)
from .recovery_local_repair import LocalRepairResult, repair_neighborhood
from .neighborhood_experiment import (
    SingleRoundResult,
    run_single_neighborhood,
    single_round_payload,
)
from .alns_acceptance import (
    AcceptanceDecision,
    accept_candidate,
    cool_temperature,
    lexicographic_key,
    strictly_better,
)
from .alns_operator_selection import AdaptiveOperatorSelector
from .kg_alns import (
    KGALNSConfig,
    KGALNSResult,
    KGFromGraphResult,
    run_kg_alns,
    run_kg_alns_from_kg,
    write_kg_alns_outputs,
)
from .phase5_generator import (
    GeneratedPhase5Instance,
    Phase5GeneratorSpec,
    generate_phase5_instance,
    instance_from_dict,
    instance_hash,
    instance_to_dict,
    load_instance,
    validate_generated_instance,
    write_instance,
)
from .phase5_experiments import (
    ABLATION_ALGORITHMS,
    COMPARISON_ALGORITHMS,
    AlgorithmSpec,
    ExperimentProtocol,
    SharedInitial,
    append_result_jsonl,
    enrich_records_with_metrics,
    load_completed_run_ids,
    prepare_shared_initial,
    read_jsonl,
    run_one_experiment,
    summarize_records,
    write_records_csv,
    write_summary_csv,
)
from .benchmark_adapters import (
    BenchmarkEntry,
    BenchmarkInventory,
    PublicIPPSParseResult,
    adapt_peng_operation_table,
    add_synthetic_qualification_extension,
    discover_local_benchmarks,
    load_peng_public_dataset,
    parse_fjs_benchmark,
    parse_ipps_file,
    parse_standard_fjsp_text,
)
from .paired_instance_generator import (
    MasterInstance,
    NestedFlexibilitySpec,
    PairedVariant,
    build_flexibility_variant,
    build_master_from_instance,
    build_master_from_phase5,
    build_nested_flexibility_levels,
    create_route_qualification_synergy_master,
    create_paired_variants,
    duplicate_with_budget,
    instance_is_subset,
    preconfigure_qualifications,
    rank_recoverable_qualifications,
    select_baseline_routes,
    validate_paired_variants,
    write_master,
    write_variant,
)
from .qualification_sharing_metrics import (
    QualificationUse,
    SharingMetrics,
    compare_sharing_metrics,
    compute_sharing_metrics,
    create_shared_vs_split_qualification_pair,
)
from .qualification_data_generator import (
    QualificationBuild,
    build_budget_variants,
    build_ipps_primary_qualification_model,
    build_omega_hurink_qualification_layer,
)

__all__ = [
    "CapabilitySet",
    "IppsInstance",
    "Job",
    "JointSolution",
    "Machine",
    "Operation",
    "Recipe",
    "Route",
    "SolutionViolation",
    "evaluate_joint_solution",
    "format_operation_key",
    "validate_joint_solution",
    "ProcessCategory",
    "RecoveryCapabilityState",
    "RecoveryInstance",
    "RecoveryJob",
    "RecoveryMachine",
    "RecoveryOperation",
    "RecoveryRoute",
    "RecoverySolution",
    "RecoveryViolation",
    "RecoverySolverConfig",
    "RecoveryScenario",
    "RecoverySolveOutcome",
    "solve_recovery_instance",
    "recompute_recovery_metrics",
    "validate_recovery_solution",
    "build_result_payload",
    "write_result_csv",
    "write_result_json",
    "FeatureDemand",
    "JobDemand",
    "MethodSpec",
    "ProcessKnowledgeGraph",
    "ProcessRuleSet",
    "QualificationSpec",
    "CandidateOperation",
    "MachineOption",
    "RouteCandidate",
    "RouteGenerationResult",
    "build_recovery_instance_from_candidates",
    "deduplicate_candidates",
    "generate_candidate_routes",
    "generate_candidate_routes_rule_baseline",
    "DecisionAssociations",
    "analyze_decision_associations",
    "FusionWeights",
    "JobAssociationScore",
    "NeighborhoodSelection",
    "select_neighborhood",
    "LocalRepairResult",
    "repair_neighborhood",
    "SingleRoundResult",
    "run_single_neighborhood",
    "single_round_payload",
    "AcceptanceDecision",
    "accept_candidate",
    "cool_temperature",
    "lexicographic_key",
    "strictly_better",
    "AdaptiveOperatorSelector",
    "KGALNSConfig",
    "KGALNSResult",
    "KGFromGraphResult",
    "run_kg_alns",
    "run_kg_alns_from_kg",
    "write_kg_alns_outputs",
    "Phase5GeneratorSpec",
    "GeneratedPhase5Instance",
    "generate_phase5_instance",
    "validate_generated_instance",
    "write_instance",
    "load_instance",
    "instance_to_dict",
    "instance_from_dict",
    "instance_hash",
    "AlgorithmSpec",
    "ExperimentProtocol",
    "SharedInitial",
    "COMPARISON_ALGORITHMS",
    "ABLATION_ALGORITHMS",
    "prepare_shared_initial",
    "run_one_experiment",
    "append_result_jsonl",
    "load_completed_run_ids",
    "read_jsonl",
    "enrich_records_with_metrics",
    "summarize_records",
    "write_records_csv",
    "write_summary_csv",
    "BenchmarkEntry",
    "BenchmarkInventory",
    "PublicIPPSParseResult",
    "discover_local_benchmarks",
    "load_peng_public_dataset",
    "adapt_peng_operation_table",
    "add_synthetic_qualification_extension",
    "parse_fjs_benchmark",
    "parse_ipps_file",
    "parse_standard_fjsp_text",
    "MasterInstance",
    "PairedVariant",
    "NestedFlexibilitySpec",
    "build_master_from_phase5",
    "build_master_from_instance",
    "create_route_qualification_synergy_master",
    "select_baseline_routes",
    "create_paired_variants",
    "build_flexibility_variant",
    "build_nested_flexibility_levels",
    "instance_is_subset",
    "validate_paired_variants",
    "duplicate_with_budget",
    "rank_recoverable_qualifications",
    "preconfigure_qualifications",
    "write_master",
    "write_variant",
    "QualificationUse",
    "SharingMetrics",
    "compute_sharing_metrics",
    "compare_sharing_metrics",
    "create_shared_vs_split_qualification_pair",
    "QualificationBuild",
    "build_omega_hurink_qualification_layer",
    "build_ipps_primary_qualification_model",
    "build_budget_variants",
]
