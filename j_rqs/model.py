"""Minimal trusted data model for J-RQS plus an independent joint-solution checker.

The checker in this module is deliberately implemented from the *semantics*
(route closure, capability gating, budget, non-overlap, precedence) and shares
no code with the CP-SAT model, so it can be used to cross-validate solver output.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Mapping, Sequence


# --------------------------------------------------------------------------------------
# Structural entities
# --------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Recipe:
    """A process requirement: process family plus feature/precision class.

    ``family`` is the required process family (e.g. ``TURNING``), ``feature_class``
    is the required feature/precision class (e.g. ``THREAD_FINE``).  A recipe is
    therefore *not* a machine type: several machine types may be physically
    compatible with the same recipe as long as they declare both the family and
    the feature class.
    """

    recipe_id: str
    family: str
    feature_class: str
    description: str = ""

    def __post_init__(self) -> None:
        if not self.recipe_id:
            raise ValueError("recipe_id must be non-empty")
        if not self.family:
            raise ValueError("family must be non-empty")
        if not self.feature_class:
            raise ValueError("feature_class must be non-empty")


@dataclass(frozen=True, slots=True)
class Machine:
    """A physical machine with declared capability envelope.

    ``capable_families`` and ``supported_feature_classes`` describe what the
    machine can *physically* do.  This is distinct from whether the machine is
    currently *qualified* for a recipe (see :class:`CapabilitySet`).
    """

    machine_id: int
    name: str
    machine_type: str
    capable_families: frozenset[str]
    supported_feature_classes: frozenset[str]
    cost_factor: int = 1
    declared_classes: frozenset[tuple[str, str]] | None = None
    declarations_are_explicit: bool = field(init=False, default=True)

    def __post_init__(self) -> None:
        if int(self.machine_id) < 1:
            raise ValueError("machine_id must be >= 1 (machine ids are 1-based)")
        if not self.capable_families:
            raise ValueError(f"machine {self.machine_id}: capable_families must be non-empty")
        if not self.supported_feature_classes:
            raise ValueError(
                f"machine {self.machine_id}: supported_feature_classes must be non-empty"
            )
        if int(self.cost_factor) < 1:
            raise ValueError(f"machine {self.machine_id}: cost_factor must be >= 1")
        # Declared (family, feature_class) pairs are the *only* capabilities this machine
        # has.  When they are not supplied explicitly the cross product of the two
        # attribute sets is used, which is the historical (permissive) behaviour; the
        # ``declarations_are_explicit`` flag lets callers check which convention an
        # instance relies on.
        if self.declared_classes is None:
            derived = frozenset(
                (family, cls)
                for family in self.capable_families
                for cls in self.supported_feature_classes
            )
            object.__setattr__(self, "declared_classes", derived)
            object.__setattr__(self, "declarations_are_explicit", False)
        else:
            declared = frozenset(self.declared_classes)
            families = {f for f, _c in declared}
            classes = {c for _f, c in declared}
            if families != set(self.capable_families):
                raise ValueError(
                    f"machine {self.machine_id}: capable_families {sorted(self.capable_families)} "
                    f"does not match the declared pairs {sorted(families)}"
                )
            if classes != set(self.supported_feature_classes):
                raise ValueError(
                    f"machine {self.machine_id}: supported_feature_classes "
                    f"{sorted(self.supported_feature_classes)} does not match the declared "
                    f"pairs {sorted(classes)}"
                )
            object.__setattr__(self, "declared_classes", declared)
            object.__setattr__(self, "declarations_are_explicit", True)


@dataclass(frozen=True, slots=True)
class Operation:
    """One operation inside one route: a recipe plus per-machine processing times."""

    index: int
    recipe_id: str
    times: tuple[tuple[int, int], ...]  # ((machine_id, proc_time), ...) sorted by machine

    def __post_init__(self) -> None:
        if int(self.index) < 1:
            raise ValueError("operation index must be >= 1")
        if not self.times:
            raise ValueError(f"operation {self.index}: must have at least one machine option")
        seen = set()
        for machine_id, proc_time in self.times:
            if int(machine_id) < 1:
                raise ValueError("machine_id must be >= 1")
            if int(proc_time) <= 0:
                raise ValueError("processing times must be positive integers")
            if machine_id in seen:
                raise ValueError(f"operation {self.index}: duplicate machine {machine_id}")
            seen.add(machine_id)

    def processing_time(self, machine_id: int) -> int:
        for mid, proc in self.times:
            if mid == machine_id:
                return proc
        raise KeyError(f"machine {machine_id} is not an option of operation {self.index}")

    @property
    def machines(self) -> tuple[int, ...]:
        return tuple(mid for mid, _ in self.times)

    @property
    def min_time(self) -> int:
        return min(proc for _, proc in self.times)


@dataclass(frozen=True, slots=True)
class Route:
    """A pre-validated process route: an ordered (linear) chain of operations."""

    route_id: str
    operations: tuple[Operation, ...]
    label: str = ""

    def __post_init__(self) -> None:
        if not self.route_id:
            raise ValueError("route_id must be non-empty")
        if not self.operations:
            raise ValueError(f"route {self.route_id}: must contain at least one operation")
        expected = tuple(range(1, len(self.operations) + 1))
        actual = tuple(op.index for op in self.operations)
        if actual != expected:
            raise ValueError(
                f"route {self.route_id}: operation indices must be the chain 1..n, got {actual}"
            )

    @property
    def length(self) -> int:
        return len(self.operations)


@dataclass(frozen=True, slots=True)
class Job:
    job_id: int
    routes: tuple[Route, ...]

    def __post_init__(self) -> None:
        if int(self.job_id) < 1:
            raise ValueError("job_id must be >= 1")
        if not self.routes:
            raise ValueError(f"job {self.job_id}: must have at least one route")
        ids = [route.route_id for route in self.routes]
        if len(set(ids)) != len(ids):
            raise ValueError(f"job {self.job_id}: duplicate route ids {ids}")

    def route(self, route_id: str) -> Route:
        for route in self.routes:
            if route.route_id == route_id:
                return route
        raise KeyError(f"job {self.job_id} has no route {route_id}")

    @property
    def route_ids(self) -> tuple[str, ...]:
        return tuple(route.route_id for route in self.routes)


@dataclass(frozen=True, slots=True)
class CapabilitySet:
    """Qualification state of the shop, per recipe.

    ``eligible``   : machines that can process the recipe right now (cost 0).
    ``qualifiable``: physically compatible machines that are NOT yet qualified,
                     mapped to the one-off qualification cost.

    Both are subsets of the *derived* physical compatibility set; the instance
    constructor enforces this.
    """

    eligible: Mapping[str, frozenset[int]]
    qualifiable: Mapping[str, Mapping[int, int]]

    def eligible_machines(self, recipe_id: str) -> frozenset[int]:
        return frozenset(self.eligible.get(recipe_id, frozenset()))

    def qualifiable_costs(self, recipe_id: str) -> Mapping[int, int]:
        return self.qualifiable.get(recipe_id, {})

    def all_options(self, recipe_id: str) -> frozenset[int]:
        return self.eligible_machines(recipe_id) | frozenset(
            self.qualifiable_costs(recipe_id).keys()
        )


# --------------------------------------------------------------------------------------
# Instance
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class IppsInstance:
    """Static IPPS-I instance with shared recipes and a qualification budget."""

    instance_id: str
    jobs: tuple[Job, ...]
    machines: tuple[Machine, ...]
    recipes: tuple[Recipe, ...]
    capability: CapabilitySet
    budget: int
    notes: str = ""
    tags: tuple[str, ...] = field(default=())

    # ---- construction-time consistency -------------------------------------------------
    def __post_init__(self) -> None:
        if int(self.budget) < 0:
            raise ValueError("budget must be >= 0")
        job_ids = [job.job_id for job in self.jobs]
        if job_ids != list(range(1, len(self.jobs) + 1)):
            raise ValueError(f"job ids must be contiguous 1..n, got {job_ids}")
        machine_ids = [machine.machine_id for machine in self.machines]
        if machine_ids != list(range(1, len(self.machines) + 1)):
            raise ValueError(f"machine ids must be contiguous 1..n, got {machine_ids}")
        recipe_ids = [recipe.recipe_id for recipe in self.recipes]
        if len(set(recipe_ids)) != len(recipe_ids):
            raise ValueError("duplicate recipe ids")
        object.__setattr__(self, "_machine_by_id", {m.machine_id: m for m in self.machines})
        object.__setattr__(self, "_recipe_by_id", {r.recipe_id: r for r in self.recipes})
        object.__setattr__(self, "_job_by_id", {j.job_id: j for j in self.jobs})
        self._check_capability_consistency()

    # ---- lookups -----------------------------------------------------------------------
    @property
    def num_jobs(self) -> int:
        return len(self.jobs)

    @property
    def num_machines(self) -> int:
        return len(self.machines)

    def machine(self, machine_id: int) -> Machine:
        return self._machine_by_id[machine_id]

    def recipe(self, recipe_id: str) -> Recipe:
        return self._recipe_by_id[recipe_id]

    def job(self, job_id: int) -> Job:
        return self._job_by_id[job_id]

    def physically_compatible(self, recipe_id: str, machine_id: int) -> bool:
        recipe = self.recipe(recipe_id)
        machine = self.machine(machine_id)
        return (recipe.family, recipe.feature_class) in machine.declared_classes

    def compatible_machines(self, recipe_id: str) -> frozenset[int]:
        return frozenset(
            machine.machine_id
            for machine in self.machines
            if self.physically_compatible(recipe_id, machine.machine_id)
        )

    def qualification_cost(self, recipe_id: str, machine_id: int) -> int:
        return int(self.capability.qualifiable_costs(recipe_id).get(machine_id, 0))

    def _check_capability_consistency(self) -> None:
        for recipe_id in {r.recipe_id for r in self.recipes}:
            compatible = self.compatible_machines(recipe_id)
            eligible = self.capability.eligible_machines(recipe_id)
            qualifiable = frozenset(self.capability.qualifiable_costs(recipe_id).keys())
            overlap = eligible & qualifiable
            if overlap:
                raise ValueError(
                    f"recipe {recipe_id}: machines {sorted(overlap)} are both eligible "
                    "and qualifiable"
                )
            outside = (eligible | qualifiable) - compatible
            if outside:
                raise ValueError(
                    f"recipe {recipe_id}: machines {sorted(outside)} are declared eligible/"
                    "qualifiable but are NOT physically compatible (paying a qualification "
                    "cost must never grant capability to an incompatible machine)"
                )
            for machine_id, cost in self.capability.qualifiable_costs(recipe_id).items():
                if int(cost) <= 0:
                    raise ValueError(
                        f"recipe {recipe_id}, machine {machine_id}: qualification cost "
                        "must be a positive integer (cost 0 means eligible)"
                    )
        # every operation must have at least one *usable* machine option
        for job in self.jobs:
            for route in job.routes:
                for op in route.operations:
                    usable = self.capability.all_options(op.recipe_id)
                    unusable = set(op.machines) - usable
                    if unusable:
                        raise ValueError(
                            f"job {job.job_id} route {route.route_id} op {op.index}: "
                            f"machine options {sorted(unusable)} are neither eligible nor "
                            f"qualifiable for recipe {op.recipe_id}"
                        )
                    if not set(op.machines) <= self.compatible_machines(op.recipe_id):
                        raise ValueError(
                            f"job {job.job_id} route {route.route_id} op {op.index}: "
                            "machine options are not physically compatible"
                        )

    # ---- diagnostics -------------------------------------------------------------------
    def capability_audit(self) -> dict:
        """Report recipes/machines where physical compatibility is not fully covered."""
        uncovered = {}
        for recipe in self.recipes:
            compatible = self.compatible_machines(recipe.recipe_id)
            covered = self.capability.all_options(recipe.recipe_id)
            gap = compatible - covered
            if gap:
                uncovered[recipe.recipe_id] = sorted(gap)
        return {
            "recipe_count": len(self.recipes),
            "emergent_machines_with_no_option": uncovered,
            "total_qualifiable_pairs": sum(
                len(self.capability.qualifiable_costs(r.recipe_id)) for r in self.recipes
            ),
            "max_possible_cost": sum(
                sum(self.capability.qualifiable_costs(r.recipe_id).values())
                for r in self.recipes
            ),
        }

    def sharing_profile(self) -> dict:
        """How much a single qualification can serve several operations."""
        uses: dict[str, list[tuple[int, str, int]]] = {}
        for job in self.jobs:
            for route in job.routes:
                for op in route.operations:
                    uses.setdefault(op.recipe_id, []).append((job.job_id, route.route_id, op.index))
        shared = {r: u for r, u in uses.items() if len(u) > 1}
        return {
            "recipe_use_counts": {r: len(u) for r, u in sorted(uses.items())},
            "num_recipes": len(uses),
            "num_shared_recipes": len(shared),
            "max_use_count": max((len(u) for u in uses.values()), default=0),
            "private_recipe_count": sum(1 for u in uses.values() if len(u) == 1),
        }

    @property
    def horizon(self) -> int:
        """Safe upper bound on any feasible makespan (all jobs sequential)."""
        total = 0
        for job in self.jobs:
            per_route = [
                sum(max(proc for _, proc in op.times) for op in route.operations)
                for route in job.routes
            ]
            total += max(per_route)
        return int(max(total, 1))

    def estimate_min_feasible_qualification_cost(self) -> int | None:
        """Per-job cheapest qualification cost that makes *some* route usable.

        This is a diagnostic **upper bound** on the minimal feasible qualification
        cost, computed route by route: for each recipe of a route that has no
        eligible machine covering any of the route's operations, pay for the
        cheapest qualifiable machine that can serve one of those operations.
        It does not attempt to be the true minimum (that is a covering problem),
        and it never underestimates feasibility requirements because it always
        keeps at least the eligible machines available.

        Returns ``None`` when some job has no route that can be made usable even
        with every qualifiable capability open (structurally infeasible instance).
        """
        total = 0
        for job in self.jobs:
            best: int | None = None
            for route in job.routes:
                feasible = True
                cost = 0
                needed: dict[str, set[int]] = {}
                for op in route.operations:
                    if not (set(op.machines) & self.capability.all_options(op.recipe_id)):
                        feasible = False
                        break
                    needed.setdefault(op.recipe_id, set()).update(
                        m for m in op.machines
                        if m in self.capability.qualifiable_costs(op.recipe_id)
                    )
                if not feasible:
                    continue
                for recipe_id, machines in needed.items():
                    if self.capability.eligible_machines(recipe_id):
                        continue  # an eligible machine can already serve this recipe
                    if not machines:
                        feasible = False
                        break
                    costs = self.capability.qualifiable_costs(recipe_id)
                    cost += min(int(costs[m]) for m in machines)
                if feasible and (best is None or cost < best):
                    best = cost
            if best is None:
                return None
            total += best
        return int(total)


# --------------------------------------------------------------------------------------
# Joint solution + independent checker
# --------------------------------------------------------------------------------------


def format_operation_key(job_id: int, route_id: str, index: int) -> str:
    return f"J{job_id}:{route_id}:{index}"


OperationKey = tuple[int, str, int]  # (job_id, route_id, index)


@dataclass(frozen=True, slots=True)
class JointSolution:
    """A complete joint decision: routes + activated capabilities + schedule."""

    route_of_job: Mapping[int, str]
    activated: frozenset[tuple[str, int]]  # (recipe_id, machine_id) explicitly qualified
    assignment: Mapping[OperationKey, int]
    starts: Mapping[OperationKey, int]
    reported_makespan: int | None = None
    reported_cost: int | None = None
    source: str = ""

    @property
    def cost_total(self) -> int:
        return self.reported_cost if self.reported_cost is not None else -1


@dataclass(frozen=True, slots=True)
class SolutionViolation:
    code: str
    detail: str


def _all_routes(instance: IppsInstance) -> Iterable[tuple[int, Route]]:
    for job in instance.jobs:
        for route in job.routes:
            yield job.job_id, route


def validate_joint_solution(
    instance: IppsInstance, solution: JointSolution
) -> tuple[SolutionViolation, ...]:
    """Independent semantic checker for a joint solution.

    Checks (in order): route closure, route completeness, capability gating,
    qualification activation legality, budget, assignment validity, machine
    non-overlap, precedence and reported-value consistency.
    """
    issues: list[SolutionViolation] = []

    def add(code: str, detail: str) -> None:
        issues.append(SolutionViolation(code, detail))

    # --- 1. route closure -----------------------------------------------------------------
    if set(solution.route_of_job.keys()) != set(range(1, instance.num_jobs + 1)):
        add("ROUTE_SELECTION_INCOMPLETE",
            f"route_of_job keys {sorted(solution.route_of_job)} != jobs 1..{instance.num_jobs}")
        return tuple(issues)
    executed: set[OperationKey] = set()
    for job in instance.jobs:
        route_id = solution.route_of_job[job.job_id]
        if route_id not in job.route_ids:
            add("ROUTE_UNKNOWN", f"job {job.job_id}: unknown route {route_id}")
            continue
        route = job.route(route_id)
        for op in route.operations:
            executed.add((job.job_id, route_id, op.index))

    # --- 2. route completeness: no missing / no extra -------------------------------------
    missing = executed - set(solution.assignment.keys())
    if missing:
        add("EXECUTED_OPERATION_UNASSIGNED",
            f"{len(missing)} executed operations missing from assignment: "
            f"{sorted(format_operation_key(*k) for k in missing)[:6]}")
    extra = set(solution.assignment.keys()) - executed
    if extra:
        add("UNSELECTED_ROUTE_OPERATION_EXECUTED",
            "operations from unselected routes are assigned (route mixing or phantom ops): "
            f"{sorted(format_operation_key(*k) for k in extra)[:6]}")
    if missing:
        return tuple(issues)

    # --- 3. qualification activation legality --------------------------------------------
    for recipe_id, machine_id in sorted(solution.activated):
        if recipe_id not in {r.recipe_id for r in instance.recipes}:
            add("QUALIFICATION_UNKNOWN_RECIPE", f"unknown recipe {recipe_id}")
            continue
        if not instance.physically_compatible(recipe_id, machine_id):
            add("QUALIFICATION_PHYSICALLY_INCOMPATIBLE",
                f"({recipe_id}, M{machine_id}) is not physically compatible")
        if machine_id in instance.capability.eligible_machines(recipe_id):
            add("QUALIFICATION_REDUNDANT",
                f"({recipe_id}, M{machine_id}) is already eligible; paying for it is invalid")
        if machine_id not in instance.capability.qualifiable_costs(recipe_id):
            add("QUALIFICATION_NOT_OFFERED",
                f"({recipe_id}, M{machine_id}) is not offered as a qualifiable capability")

    # --- 4. budget ------------------------------------------------------------------------
    cost = 0
    for recipe_id, machine_id in solution.activated:
        cost += int(instance.qualification_cost(recipe_id, machine_id))
    if cost > instance.budget:
        add("BUDGET_EXCEEDED", f"qualification cost {cost} > budget {instance.budget}")
    if solution.reported_cost is not None and int(solution.reported_cost) != cost:
        add("REPORTED_COST_MISMATCH",
            f"reported cost {solution.reported_cost} != recomputed {cost}")

    # --- 5. capability gating of assignments ---------------------------------------------
    assignment_errors = False
    for key in sorted(solution.assignment):
        job_id, route_id, index = key
        if route_id not in instance.job(job_id).route_ids:
            add("UNKNOWN_ROUTE_IN_ASSIGNMENT",
                f"{format_operation_key(*key)}: route {route_id} is not a route of job {job_id}")
            assignment_errors = True
            continue
        route = instance.job(job_id).route(route_id)
        op = route.operations[index - 1]
        machine_id = int(solution.assignment[key])
        if machine_id not in op.machines:
            add("MACHINE_NOT_AN_OPTION",
                f"{format_operation_key(*key)}: M{machine_id} is not an option "
                f"(options {list(op.machines)})")
            assignment_errors = True
            continue
        if not instance.physically_compatible(op.recipe_id, machine_id):
            add("MACHINE_PHYSICALLY_INCOMPATIBLE",
                f"{format_operation_key(*key)}: M{machine_id} incompatible with "
                f"recipe {op.recipe_id}")
            assignment_errors = True
        if machine_id in instance.capability.qualifiable_costs(op.recipe_id):
            if (op.recipe_id, machine_id) not in solution.activated:
                add("UNACTIVATED_QUALIFIABLE_MACHINE_USED",
                    f"{format_operation_key(*key)}: M{machine_id} is qualifiable but not "
                    f"activated for recipe {op.recipe_id}")
                assignment_errors = True
    if assignment_errors:
        # timing / overlap / reporting checks are meaningless while the machine
        # assignment itself is invalid; report what is already known.
        return tuple(issues)

    # --- 6. timing: non-negative, exact durations ----------------------------------------
    end_at: dict[OperationKey, int] = {}
    for key in sorted(solution.assignment):
        if key not in solution.starts:
            add("MISSING_START_TIME", f"{format_operation_key(*key)} has no start time")
            continue
        job_id, route_id, index = key
        op = instance.job(job_id).route(route_id).operations[index - 1]
        start = int(solution.starts[key])
        if start < 0:
            add("NEGATIVE_START", f"{format_operation_key(*key)}: start {start} < 0")
        end_at[key] = start + op.processing_time(int(solution.assignment[key]))
    if len(end_at) != len(solution.assignment):
        return tuple(issues)

    # --- 7. precedence along each selected route chain ------------------------------------
    for job in instance.jobs:
        route_id = solution.route_of_job[job.job_id]
        route = job.route(route_id)
        for previous, current in zip(route.operations, route.operations[1:]):
            prev_key = (job.job_id, route_id, previous.index)
            cur_key = (job.job_id, route_id, current.index)
            if end_at[prev_key] > int(solution.starts[cur_key]):
                add("PRECEDENCE_VIOLATED",
                    f"job {job.job_id}: {format_operation_key(*prev_key)} ends at "
                    f"{end_at[prev_key]} but {format_operation_key(*cur_key)} starts at "
                    f"{solution.starts[cur_key]}")

    # --- 8. machine non-overlap -----------------------------------------------------------
    by_machine: dict[int, list[tuple[int, int, OperationKey]]] = {}
    for key, machine_id in solution.assignment.items():
        by_machine.setdefault(int(machine_id), []).append(
            (int(solution.starts[key]), end_at[key], key)
        )
    for machine_id, intervals in sorted(by_machine.items()):
        ordered = sorted(intervals)
        for left, right in zip(ordered, ordered[1:]):
            if left[1] > right[0]:
                add("MACHINE_OVERLAP",
                    f"M{machine_id}: {format_operation_key(*left[2])} "
                    f"[{left[0]},{left[1]}) overlaps "
                    f"{format_operation_key(*right[2])} [{right[0]},{right[1]})")

    # --- 9. reported makespan -------------------------------------------------------------
    makespan = max(end_at.values()) if end_at else 0
    if solution.reported_makespan is not None and int(solution.reported_makespan) != makespan:
        add("REPORTED_MAKESPAN_MISMATCH",
            f"reported makespan {solution.reported_makespan} != recomputed {makespan}")
    return tuple(issues)


def evaluate_joint_solution(
    instance: IppsInstance, solution: JointSolution
) -> tuple[int, int]:
    """Return ``(makespan, qualification_cost)`` recomputed from the semantics."""
    cost = sum(
        int(instance.qualification_cost(recipe_id, machine_id))
        for recipe_id, machine_id in solution.activated
    )
    ends: list[int] = []
    for key, machine_id in solution.assignment.items():
        job_id, route_id, index = key
        op = instance.job(job_id).route(route_id).operations[index - 1]
        ends.append(int(solution.starts[key]) + op.processing_time(int(machine_id)))
    return (max(ends) if ends else 0), cost
