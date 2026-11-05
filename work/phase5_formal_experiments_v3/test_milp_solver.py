"""Small independent checks for the SciPy/HiGHS MILP reference model."""

from __future__ import annotations

import sys
import unittest
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from j_rqs.phase5e_experiments import build_kim_case  # noqa: E402
from j_rqs.benchmark_adapters import parse_ipps_file  # noqa: E402
from j_rqs.recovery_model import (  # noqa: E402
    RecoveryCapabilityState,
    ProcessCategory,
    RecoveryJob,
    RecoveryMachine,
    RecoveryOperation,
    RecoveryRoute,
    RecoveryInstance,
)
from j_rqs.recovery_solver import (  # noqa: E402
    RecoverySolverConfig,
    solve_recovery_instance,
)
from j_rqs.recovery_validation import validate_recovery_solution  # noqa: E402
from tests.test_kg_alns import partial_case, shared_case, trivial_case  # noqa: E402

from milp_solver import (  # noqa: E402
    MILPSolverConfig,
    _public_status,
    backend_available,
    solve_milp,
)


def join_case() -> RecoveryInstance:
    """One true merge: both predecessors must finish before operation 3."""

    categories = tuple(
        ProcessCategory(name, "family", "feature") for name in ("A", "B", "C")
    )
    machines = tuple(
        RecoveryMachine(index, f"M{index}", frozenset({name}))
        for index, name in enumerate(("A", "B", "C"), 1)
    )
    route = RecoveryRoute(
        "join",
        (
            RecoveryOperation(1, "A", ((1, 3),)),
            RecoveryOperation(2, "B", ((2, 5),)),
            RecoveryOperation(3, "C", ((3, 2),)),
        ),
        precedences=((1, 3), (2, 3)),
    )
    return RecoveryInstance(
        "MILP_TRUE_JOIN",
        (RecoveryJob(1, (route,)),),
        machines,
        categories,
        RecoveryCapabilityState(
            {"A": frozenset({1}), "B": frozenset({2}), "C": frozenset({3})},
            {},
        ),
        0,
    )


def or_branch_case() -> RecoveryInstance:
    """An alternative long route must not be treated as a mandatory branch."""

    category = ProcessCategory("A", "family", "feature")
    machine = RecoveryMachine(1, "M1", frozenset({"A"}))
    short = RecoveryRoute("short", (RecoveryOperation(1, "A", ((1, 2),)),))
    long = RecoveryRoute(
        "long",
        (
            RecoveryOperation(1, "A", ((1, 10),)),
            RecoveryOperation(2, "A", ((1, 10),)),
        ),
    )
    return RecoveryInstance(
        "MILP_OR_BRANCH",
        (RecoveryJob(1, (short, long)),),
        (machine,),
        (category,),
        RecoveryCapabilityState({"A": frozenset({1})}, {}),
        0,
    )


def random_small_cases() -> list[RecoveryInstance]:
    rng = random.Random(20261102)
    category = ProcessCategory("A", "family", "feature")
    machines = (
        RecoveryMachine(1, "M1", frozenset({"A"})),
        RecoveryMachine(2, "M2", frozenset({"A"})),
    )
    cases: list[RecoveryInstance] = []
    for case_no in range(3):
        jobs = []
        for job_id in (1, 2):
            routes = []
            for route_no, length in (("a", 2), ("b", 1)):
                operations = tuple(
                    RecoveryOperation(
                        index,
                        "A",
                        tuple((machine, rng.randint(1, 4)) for machine in (1, 2)),
                    )
                    for index in range(1, length + 1)
                )
                routes.append(RecoveryRoute(route_no, operations))
            jobs.append(RecoveryJob(job_id, tuple(routes)))
        cases.append(
            RecoveryInstance(
                f"MILP_RANDOM_{case_no}",
                tuple(jobs),
                machines,
                (category,),
                RecoveryCapabilityState({"A": frozenset({1, 2})}, {}),
                0,
            )
        )
    return cases


class IndependentMILPTests(unittest.TestCase):
    def solve_pair(self, instance: RecoveryInstance):
        milp = solve_milp(instance, MILPSolverConfig(time_limit_s=10.0))
        cpsat = solve_recovery_instance(
            instance,
            RecoverySolverConfig(time_limit_s=10.0, workers=1, random_seed=7),
        )
        self.assertIn(milp.status, ("OPTIMAL", "FEASIBLE"))
        self.assertIsNotNone(milp.solution)
        self.assertEqual(validate_recovery_solution(instance, milp.solution), ())
        self.assertIsNotNone(cpsat.solution)
        self.assertEqual(validate_recovery_solution(instance, cpsat.solution), ())
        return milp, cpsat

    def test_backend_is_available(self) -> None:
        self.assertTrue(backend_available())

    def test_trivial_and_partial_objectives_match(self) -> None:
        for factory in (trivial_case, partial_case):
            with self.subTest(factory=factory.__name__):
                milp, cpsat = self.solve_pair(factory()[0])
                self.assertEqual(
                    (milp.makespan, milp.recovery_count),
                    (cpsat.makespan, cpsat.recovery_count),
                )

    def test_shared_budget_zero_and_one(self) -> None:
        instance, _ = shared_case()
        for budget, expected in ((0, (20, 0)), (1, (4, 1))):
            with self.subTest(budget=budget):
                variant = RecoveryInstance(
                    f"{instance.instance_id}_B{budget}",
                    instance.jobs,
                    instance.machines,
                    instance.categories,
                    instance.capability,
                    budget,
                    tags=instance.tags,
                )
                milp, cpsat = self.solve_pair(variant)
                self.assertEqual(
                    (milp.makespan, milp.recovery_count), expected
                )
                self.assertLessEqual(milp.recovery_count, budget)

    def test_kim01_b0_matches_cpsat(self) -> None:
        build = build_kim_case(1, "shared", 0)
        self.assertTrue(
            any(len(job.routes) > 1 for job in build.instance.jobs),
            "Kim01 fixture must retain OR-expanded alternative routes",
        )
        self.assertEqual(build.audit.get("join_checks"), [])
        milp, cpsat = self.solve_pair(build.instance)
        self.assertEqual(
            (milp.makespan, milp.recovery_count),
            (cpsat.makespan, cpsat.recovery_count),
        )

    def test_infeasible_budget_status_is_not_promoted(self) -> None:
        instance, _ = trivial_case()
        infeasible = RecoveryInstance(
            "MILP_INFEASIBLE_B0",
            instance.jobs,
            instance.machines,
            instance.categories,
            RecoveryCapabilityState({}, {"A": frozenset({1})}),
            0,
            tags=instance.tags,
        )
        result = solve_milp(infeasible, MILPSolverConfig(time_limit_s=10.0))
        self.assertEqual(result.status, "INFEASIBLE")
        self.assertIsNone(result.solution)
        self.assertEqual(result.stage1_status, "SCIPY_STATUS_2")

    def test_public_status_mapping_keeps_unknown_states_distinct(self) -> None:
        self.assertEqual(_public_status(0, True), "OPTIMAL")
        self.assertEqual(_public_status(1, True), "FEASIBLE")
        self.assertEqual(_public_status(1, False), "UNKNOWN")
        self.assertEqual(_public_status(2, False), "INFEASIBLE")
        self.assertEqual(_public_status(3, True), "UNKNOWN")
        self.assertEqual(_public_status(4, True), "UNKNOWN")

    def test_true_join_matches_cpsat(self) -> None:
        milp, cpsat = self.solve_pair(join_case())
        self.assertEqual((milp.makespan, milp.recovery_count), (7, 0))
        self.assertEqual((milp.makespan, milp.recovery_count),
                         (cpsat.makespan, cpsat.recovery_count))

    def test_unselected_or_branch_is_not_processed(self) -> None:
        milp, cpsat = self.solve_pair(or_branch_case())
        self.assertEqual(milp.solution.route_of_job[1], "short")
        self.assertEqual((milp.makespan, milp.recovery_count), (2, 0))
        self.assertEqual((milp.makespan, milp.recovery_count),
                         (cpsat.makespan, cpsat.recovery_count))

    def test_random_small_instances_match_cpsat(self) -> None:
        for instance in random_small_cases():
            with self.subTest(instance=instance.instance_id):
                milp, cpsat = self.solve_pair(instance)
                self.assertEqual(
                    (milp.makespan, milp.recovery_count),
                    (cpsat.makespan, cpsat.recovery_count),
                )

    def test_public_or_join_example_matches_cpsat(self) -> None:
        path = Path(r"D:\河海研究生\大论文\第二章\ipps-drl-main\data\example\problem.ipps")
        if not path.exists():
            self.skipTest("local public IPPS example is unavailable")
        parsed = parse_ipps_file(path, instance_id="MILP_OR_JOIN_EXAMPLE")
        self.assertEqual([len(job.routes) for job in parsed.instance.jobs], [2, 1])
        milp, cpsat = self.solve_pair(parsed.instance)
        self.assertEqual(
            (milp.makespan, milp.recovery_count),
            (cpsat.makespan, cpsat.recovery_count),
        )


if __name__ == "__main__":
    unittest.main()
