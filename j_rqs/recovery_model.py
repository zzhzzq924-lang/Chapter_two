"""Canonical qualification-recovery model for the current thesis phase.

This module is intentionally separate from the historical ``model.py``:
the old module used heterogeneous purchase costs and a monetary budget.
The canonical model here uses:

* ``a[k,r]``: machine k currently has a valid qualification for category r;
* ``h[k,r]``: the qualification is currently invalid but may be recovered;
* ``q[k,r]``: the decision to recover it;
* every recovery costs exactly one unit and ``sum q <= B``.

The legacy data model remains available for historical reproducibility.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Mapping

OperationKey = tuple[int, str, int]  # (job_id, route_id, operation_index)


def format_operation_key(job_id: int, route_id: str, index: int) -> str:
    return f"J{job_id}:{route_id}:{index}"


@dataclass(frozen=True, slots=True)
class ProcessCategory:
    """A granular process requirement (family + feature class).

    Two operations may share a qualification only when they use the same
    ``category_id``.  Machine basic capability is declared against these ids,
    so a broad machine family alone cannot create a qualification.
    """

    category_id: str
    family: str
    feature_class: str
    description: str = ""

    def __post_init__(self) -> None:
        if not self.category_id:
            raise ValueError("category_id must be non-empty")
        if not self.family:
            raise ValueError(f"category {self.category_id}: family must be non-empty")
        if not self.feature_class:
            raise ValueError(
                f"category {self.category_id}: feature_class must be non-empty"
            )


@dataclass(frozen=True, slots=True)
class RecoveryOperation:
    """One uninterrupted operation with machine-dependent processing times."""

    index: int
    category_id: str
    times: tuple[tuple[int, int], ...]
    method_id: str | None = None
    feature_id: str | None = None

    def __post_init__(self) -> None:
        if int(self.index) < 1:
            raise ValueError("operation index must be >= 1")
        if not self.category_id:
            raise ValueError("operation category_id must be non-empty")
        if not self.times:
            raise ValueError(f"operation {self.index}: at least one machine is required")
        seen: set[int] = set()
        for machine_id, processing_time in self.times:
            if int(machine_id) < 1:
                raise ValueError(f"operation {self.index}: machine ids must be >= 1")
            if int(processing_time) <= 0:
                raise ValueError(f"operation {self.index}: processing time must be positive")
            if int(machine_id) in seen:
                raise ValueError(
                    f"operation {self.index}: duplicate machine {machine_id}"
                )
            seen.add(int(machine_id))

    @property
    def machines(self) -> tuple[int, ...]:
        return tuple(int(machine_id) for machine_id, _ in self.times)

    def processing_time(self, machine_id: int) -> int:
        for candidate, processing_time in self.times:
            if int(candidate) == int(machine_id):
                return int(processing_time)
        raise KeyError(
            f"machine {machine_id} is not an option of operation {self.index}"
        )

    @property
    def min_time(self) -> int:
        return min(int(processing_time) for _, processing_time in self.times)


@dataclass(frozen=True, slots=True)
class RecoveryRoute:
    """A pre-validated linear process route."""

    route_id: str
    operations: tuple[RecoveryOperation, ...]
    label: str = ""
    precedences: tuple[tuple[int, int], ...] | None = None

    def __post_init__(self) -> None:
        if not self.route_id:
            raise ValueError("route_id must be non-empty")
        if not self.operations:
            raise ValueError(f"route {self.route_id}: at least one operation is required")
        indices = tuple(operation.index for operation in self.operations)
        expected = tuple(range(1, len(self.operations) + 1))
        if indices != expected:
            raise ValueError(
                f"route {self.route_id}: operation indices must be {expected}, got {indices}"
            )
        if self.precedences is not None:
            normalized = tuple(sorted(set(
                (int(before), int(after))
                for before, after in self.precedences
            )))
            known = set(indices)
            for before, after in normalized:
                if before not in known or after not in known:
                    raise ValueError(
                        f"route {self.route_id}: precedence {(before, after)} "
                        f"references unknown operations {indices}"
                    )
                if before == after:
                    raise ValueError(
                        f"route {self.route_id}: self precedence {before}->{after}"
                    )
            successors = {index: [] for index in indices}
            indegree = {index: 0 for index in indices}
            for before, after in normalized:
                successors[before].append(after)
                indegree[after] += 1
            ready = [index for index in indices if indegree[index] == 0]
            visited = 0
            while ready:
                node = ready.pop()
                visited += 1
                for nxt in successors[node]:
                    indegree[nxt] -= 1
                    if indegree[nxt] == 0:
                        ready.append(nxt)
            if visited != len(indices):
                raise ValueError(
                    f"route {self.route_id}: precedence graph contains a cycle"
                )
            object.__setattr__(self, "precedences", normalized)

    @property
    def length(self) -> int:
        return len(self.operations)

    @property
    def precedence_pairs(self) -> tuple[tuple[int, int], ...]:
        """Immediate precedence constraints; omitted means the linear chain."""
        if self.precedences is None:
            return tuple(
                (self.operations[i].index, self.operations[i + 1].index)
                for i in range(len(self.operations) - 1)
            )
        return self.precedences

    def operation(self, index: int) -> RecoveryOperation:
        return self.operations[index - 1]

    def transitive_precedences(self) -> frozenset[tuple[int, int]]:
        """Transitive closure of the precedence DAG."""
        direct = self.precedence_pairs
        successors = {operation.index: set() for operation in self.operations}
        for before, after in direct:
            successors[before].add(after)
        closure: set[tuple[int, int]] = set()
        for start in successors:
            stack = list(successors[start])
            seen = set()
            while stack:
                node = stack.pop()
                if node in seen:
                    continue
                seen.add(node)
                closure.add((start, node))
                stack.extend(successors[node])
        return frozenset(closure)


@dataclass(frozen=True, slots=True)
class RecoveryJob:
    job_id: int
    routes: tuple[RecoveryRoute, ...]

    def __post_init__(self) -> None:
        if int(self.job_id) < 1:
            raise ValueError("job_id must be >= 1")
        if not self.routes:
            raise ValueError(f"job {self.job_id}: at least one route is required")
        route_ids = [route.route_id for route in self.routes]
        if len(set(route_ids)) != len(route_ids):
            raise ValueError(f"job {self.job_id}: duplicate route ids {route_ids}")

    @property
    def route_ids(self) -> tuple[str, ...]:
        return tuple(route.route_id for route in self.routes)

    def route(self, route_id: str) -> RecoveryRoute:
        for route in self.routes:
            if route.route_id == route_id:
                return route
        raise KeyError(f"job {self.job_id} has no route {route_id}")


@dataclass(frozen=True, slots=True)
class RecoveryMachine:
    """A machine and the process categories it can basically process."""

    machine_id: int
    name: str
    basic_categories: frozenset[str]

    def __post_init__(self) -> None:
        if int(self.machine_id) < 1:
            raise ValueError("machine_id must be >= 1")
        if not self.name:
            raise ValueError(f"machine {self.machine_id}: name must be non-empty")
        # A machine may be present but have no basic capability among the
        # categories used by a particular instance; it then cannot serve any
        # operation in that instance.


@dataclass(frozen=True, slots=True)
class RecoveryCapabilityState:
    """Current valid qualifications and recoverable qualifications.

    Both mappings are keyed by process-category id and contain machine ids.
    A pair may be currently valid or recoverable, never both.
    """

    currently_qualified: Mapping[str, frozenset[int]] = field(default_factory=dict)
    recoverable: Mapping[str, frozenset[int]] = field(default_factory=dict)

    def currently_qualified_machines(self, category_id: str) -> frozenset[int]:
        return frozenset(self.currently_qualified.get(category_id, frozenset()))

    def recoverable_machines(self, category_id: str) -> frozenset[int]:
        return frozenset(self.recoverable.get(category_id, frozenset()))

    def is_currently_qualified(self, category_id: str, machine_id: int) -> bool:
        return int(machine_id) in self.currently_qualified_machines(category_id)

    def is_recoverable(self, category_id: str, machine_id: int) -> bool:
        return int(machine_id) in self.recoverable_machines(category_id)

    def recovery_pairs(self) -> tuple[tuple[str, int], ...]:
        return tuple(sorted(
            (category_id, int(machine_id))
            for category_id, machines in self.recoverable.items()
            for machine_id in machines
        ))


@dataclass(frozen=True)
class RecoveryInstance:
    """Static IPPS-I instance under qualification-recovery semantics."""

    instance_id: str
    jobs: tuple[RecoveryJob, ...]
    machines: tuple[RecoveryMachine, ...]
    categories: tuple[ProcessCategory, ...]
    capability: RecoveryCapabilityState
    recovery_limit: int
    notes: str = ""
    tags: tuple[str, ...] = field(default=())

    def __post_init__(self) -> None:
        if int(self.recovery_limit) < 0:
            raise ValueError("recovery_limit B must be >= 0")
        job_ids = [job.job_id for job in self.jobs]
        if job_ids != list(range(1, len(self.jobs) + 1)):
            raise ValueError(f"job ids must be contiguous 1..n, got {job_ids}")
        machine_ids = [machine.machine_id for machine in self.machines]
        if machine_ids != list(range(1, len(self.machines) + 1)):
            raise ValueError(f"machine ids must be contiguous 1..n, got {machine_ids}")
        category_ids = [category.category_id for category in self.categories]
        if len(set(category_ids)) != len(category_ids):
            raise ValueError(f"duplicate category ids: {category_ids}")
        object.__setattr__(
            self, "_job_by_id", {job.job_id: job for job in self.jobs}
        )
        object.__setattr__(
            self, "_machine_by_id", {machine.machine_id: machine for machine in self.machines}
        )
        object.__setattr__(
            self, "_category_by_id",
            {category.category_id: category for category in self.categories},
        )
        self._check_consistency()

    @property
    def num_jobs(self) -> int:
        return len(self.jobs)

    @property
    def num_machines(self) -> int:
        return len(self.machines)

    def job(self, job_id: int) -> RecoveryJob:
        return self._job_by_id[int(job_id)]

    def machine(self, machine_id: int) -> RecoveryMachine:
        return self._machine_by_id[int(machine_id)]

    def category(self, category_id: str) -> ProcessCategory:
        return self._category_by_id[category_id]

    def has_basic_capability(self, machine_id: int, category_id: str) -> bool:
        return category_id in self.machine(machine_id).basic_categories

    def is_currently_qualified(self, category_id: str, machine_id: int) -> bool:
        return self.capability.is_currently_qualified(category_id, machine_id)

    def is_recoverable(self, category_id: str, machine_id: int) -> bool:
        return self.capability.is_recoverable(category_id, machine_id)

    def usable_machines(self, operation: RecoveryOperation,
                        allow_recovery: bool = True) -> tuple[int, ...]:
        return tuple(
            machine_id
            for machine_id in operation.machines
            if self.is_currently_qualified(operation.category_id, machine_id)
            or (allow_recovery
                and self.is_recoverable(operation.category_id, machine_id))
        )

    def route_has_a_usable_option(self, route: RecoveryRoute,
                                  allow_recovery: bool = True) -> bool:
        return all(
            self.usable_machines(operation, allow_recovery=allow_recovery)
            for operation in route.operations
        )

    @property
    def recovery_pairs(self) -> tuple[tuple[str, int], ...]:
        return self.capability.recovery_pairs()

    @property
    def horizon(self) -> int:
        total = 0
        for job in self.jobs:
            per_route = [
                sum(
                    max(processing_time for _, processing_time in operation.times)
                    for operation in route.operations
                )
                for route in job.routes
            ]
            total += max(per_route, default=0)
        return max(1, total)

    def _check_consistency(self) -> None:
        category_ids = {category.category_id for category in self.categories}
        machine_ids = {machine.machine_id for machine in self.machines}
        for machine in self.machines:
            unknown = machine.basic_categories - category_ids
            if unknown:
                raise ValueError(
                    f"machine {machine.machine_id}: unknown basic categories {sorted(unknown)}"
                )
        for category_id in set(self.capability.currently_qualified) | set(
                self.capability.recoverable):
            if category_id not in category_ids:
                raise ValueError(f"capability references unknown category {category_id}")
        for category_id in category_ids:
            current = self.capability.currently_qualified_machines(category_id)
            recoverable = self.capability.recoverable_machines(category_id)
            overlap = current & recoverable
            if overlap:
                raise ValueError(
                    f"category {category_id}: machines {sorted(overlap)} are both "
                    "currently qualified and recoverable"
                )
            for machine_id in current | recoverable:
                if machine_id not in machine_ids:
                    raise ValueError(
                        f"capability {category_id}@M{machine_id}: unknown machine"
                    )
                if not self.has_basic_capability(machine_id, category_id):
                    raise ValueError(
                        f"capability {category_id}@M{machine_id}: machine lacks basic "
                        "process capability"
                    )
        for job in self.jobs:
            for route in job.routes:
                for operation in route.operations:
                    if operation.category_id not in category_ids:
                        raise ValueError(
                            f"job {job.job_id} route {route.route_id} op "
                            f"{operation.index}: unknown category {operation.category_id}"
                        )
                    for machine_id in operation.machines:
                        if machine_id not in machine_ids:
                            raise ValueError(
                                f"job {job.job_id} route {route.route_id} op "
                                f"{operation.index}: unknown machine {machine_id}"
                            )
                        if not self.has_basic_capability(
                                machine_id, operation.category_id):
                            raise ValueError(
                                f"job {job.job_id} route {route.route_id} op "
                                f"{operation.index}: M{machine_id} lacks basic capability "
                                f"for {operation.category_id}"
                            )

    @classmethod
    def from_ipps_instance(
        cls,
        instance,
        recovery_limit: int,
        *,
        instance_id: str | None = None,
    ) -> "RecoveryInstance":
        """Convert a legacy heterogeneous-cost instance to count semantics.

        Legacy ``eligible`` becomes currently valid ``a``; legacy
        ``qualifiable`` becomes recoverable ``h``.  The legacy monetary budget
        and all legacy per-pair costs are ignored; the caller must supply B.
        """

        categories = tuple(
            ProcessCategory(
                recipe.recipe_id,
                recipe.family,
                recipe.feature_class,
                recipe.description,
            )
            for recipe in instance.recipes
        )
        machines = []
        for machine in instance.machines:
            basic = frozenset(
                recipe.recipe_id
                for recipe in instance.recipes
                if (recipe.family, recipe.feature_class) in machine.declared_classes
            )
            machines.append(
                RecoveryMachine(machine.machine_id, machine.name, basic)
            )
        jobs = []
        for job in instance.jobs:
            routes = []
            for route in job.routes:
                operations = tuple(
                    RecoveryOperation(
                        operation.index,
                        operation.recipe_id,
                        tuple((int(machine_id), int(processing_time))
                              for machine_id, processing_time in operation.times),
                    )
                    for operation in route.operations
                )
                routes.append(RecoveryRoute(route.route_id, operations, route.label))
            jobs.append(RecoveryJob(job.job_id, tuple(routes)))
        capability = RecoveryCapabilityState(
            currently_qualified={
                recipe.recipe_id: frozenset(
                    instance.capability.eligible_machines(recipe.recipe_id)
                )
                for recipe in instance.recipes
            },
            recoverable={
                recipe.recipe_id: frozenset(
                    instance.capability.qualifiable_costs(recipe.recipe_id).keys()
                )
                for recipe in instance.recipes
            },
        )
        return cls(
            instance_id=instance_id or f"{instance.instance_id}_RECOVERY",
            jobs=tuple(jobs),
            machines=tuple(machines),
            categories=categories,
            capability=capability,
            recovery_limit=int(recovery_limit),
            notes=(
                f"converted from {instance.instance_id}; legacy monetary budget "
                f"{instance.budget} and heterogeneous costs were ignored; "
                f"recovery_limit={recovery_limit}"
                + (f"; {instance.notes}" if instance.notes else "")
            ),
            tags=tuple(instance.tags) + ("RECOVERY_CONVERTED",),
        )


@dataclass(frozen=True, slots=True)
class RecoverySolution:
    """A complete joint route/assignment/recovery/schedule decision."""

    route_of_job: Mapping[int, str]
    recovered: frozenset[tuple[str, int]]
    assignment: Mapping[OperationKey, int]
    starts: Mapping[OperationKey, int]
    reported_makespan: int | None = None
    reported_recovery_count: int | None = None
    source: str = ""

    @property
    def recovery_count(self) -> int:
        return len(self.recovered)

    @property
    def recovered_pairs(self) -> tuple[tuple[str, int], ...]:
        return tuple(sorted(self.recovered))


@dataclass(frozen=True, slots=True)
class RecoveryViolation:
    code: str
    detail: str


def _all_executed_operations(
    instance: RecoveryInstance, solution: RecoverySolution
) -> set[OperationKey]:
    executed: set[OperationKey] = set()
    for job in instance.jobs:
        route_id = solution.route_of_job.get(job.job_id)
        if route_id is None or route_id not in job.route_ids:
            continue
        route = job.route(route_id)
        for operation in route.operations:
            executed.add((job.job_id, route_id, operation.index))
    return executed
