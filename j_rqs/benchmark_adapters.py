"""Inventory and adapters for locally available benchmark material."""

from __future__ import annotations

import hashlib
import json
import itertools
from collections import defaultdict, deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping

from .recovery_model import (
    ProcessCategory,
    RecoveryCapabilityState,
    RecoveryInstance,
    RecoveryJob,
    RecoveryMachine,
    RecoveryOperation,
    RecoveryRoute,
)


@dataclass(frozen=True, slots=True)
class BenchmarkEntry:
    benchmark_id: str
    path: str
    source_type: str
    original_source: str
    version_or_instance: str
    sha256: str
    fixed_jobs_and_machines: bool
    operation_machine_times: bool
    legal_alternative_routes: bool
    current_qualifications: bool
    recoverable_qualifications: bool
    cross_job_shared_qualifications: bool
    usable_for_fjsp_validation: bool
    usable_for_route_selection: bool
    usable_for_qualification_recovery: bool
    notes: str


@dataclass(frozen=True, slots=True)
class BenchmarkInventory:
    workspace_root: str
    entries: tuple[BenchmarkEntry, ...]
    missing_standard_families: tuple[str, ...]
    acquisition_notes: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "workspace_root": self.workspace_root,
            "entries": [asdict(entry) for entry in self.entries],
            "missing_standard_families": list(self.missing_standard_families),
            "acquisition_notes": list(self.acquisition_notes),
        }


@dataclass(frozen=True, slots=True)
class PublicIPPSParseResult:
    instance: RecoveryInstance
    num_nodes: int
    route_counts: Mapping[int, int]
    join_checks: tuple[str, ...]
    real_operation_count: int
    candidate_option_count: int


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_peng_public_dataset(path: str | Path) -> dict[str, Any]:
    target = Path(path)
    payload = json.loads(target.read_text(encoding="utf-8"))
    if set(payload) != {"dataset", "summary"}:
        raise ValueError("unexpected Peng public dataset schema")
    summary = payload["summary"]
    if summary["total_operation_entries"] != 386:
        raise ValueError(
            "the parsed Peng dataset no longer has the verified 386 entries"
        )
    if summary["pair_count_consistency_problems"]:
        raise ValueError("Peng dataset contains machine/time count mismatches")
    return payload


def adapt_peng_operation_table(
    payload: dict[str, Any],
    job_id: int,
) -> dict[int, tuple[tuple[int, int], ...]]:
    """Return one job's parsed operation-machine-time table.

    This is an operation-table adapter only. It deliberately does not assign a
    sequential precedence chain, because the OR/JOIN topology is unavailable.
    """
    dataset = payload.get("dataset", {})
    job_key = str(int(job_id))
    if job_key not in dataset:
        raise KeyError(f"job {job_id} is absent from the parsed Peng dataset")
    table = {}
    for operation_id, rows in sorted(
        dataset[job_key].items(), key=lambda item: int(item[0])
    ):
        options = tuple(
            (int(machine_id), int(processing_time))
            for machine_id, processing_time in rows
        )
        if not options:
            raise ValueError(f"job {job_id} op {operation_id}: no options")
        for machine_id, processing_time in options:
            if not 1 <= machine_id <= 16 or processing_time <= 0:
                raise ValueError(
                    f"job {job_id} op {operation_id}: invalid option"
                )
        table[int(operation_id)] = options
    return table


def parse_standard_fjsp_text(
    text: str,
    *,
    instance_id: str,
    source_reference: str = "",
    source_type: str = "STANDARD_FJSP_TEXT_FORMAT",
) -> RecoveryInstance:
    """Parse the common flexible-job-shop text layout.

    First line: ``num_jobs num_machines``. Each following job line starts with
    its operation count, then repeats ``num_alternatives (machine time)*``.
    This adapter is ready for externally downloaded standard FJSP files; the
    test fixture used locally is not claimed to be a public benchmark.
    """
    tokens = [int(token) for token in text.split()]
    if len(tokens) < 2:
        raise ValueError("FJSP text must start with job and machine counts")
    num_jobs, num_machines = tokens[0], tokens[1]
    if num_jobs < 1 or num_machines < 1:
        raise ValueError("job and machine counts must be positive")
    cursor = 2
    jobs = []
    machine_categories: dict[int, set[str]] = {
        machine_id: set() for machine_id in range(1, num_machines + 1)
    }
    categories = []
    for job_id in range(1, num_jobs + 1):
        if cursor >= len(tokens):
            raise ValueError(f"truncated job {job_id}")
        operation_count = tokens[cursor]
        cursor += 1
        operations = []
        for operation_index in range(1, operation_count + 1):
            if cursor >= len(tokens):
                raise ValueError(f"truncated J{job_id}/O{operation_index}")
            alternative_count = tokens[cursor]
            cursor += 1
            times = []
            for _ in range(alternative_count):
                if cursor + 1 >= len(tokens):
                    raise ValueError(f"truncated J{job_id}/O{operation_index}")
                machine_id, processing_time = tokens[cursor:cursor + 2]
                cursor += 2
                if not 1 <= machine_id <= num_machines:
                    raise ValueError(
                        f"J{job_id}/O{operation_index}: machine {machine_id}"
                    )
                if processing_time <= 0:
                    raise ValueError(
                        f"J{job_id}/O{operation_index}: non-positive time"
                    )
                times.append((machine_id, processing_time))
            category_id = f"fjsp_cat_j{job_id}_o{operation_index}"
            categories.append(
                ProcessCategory(category_id, "FJSP", "OPERATION")
            )
            for machine_id, _ in times:
                machine_categories[machine_id].add(category_id)
            operations.append(
                RecoveryOperation(operation_index, category_id, tuple(times))
            )
        jobs.append(
            RecoveryJob(job_id, (RecoveryRoute("R1", tuple(operations)),))
        )
    if cursor != len(tokens):
        raise ValueError("unexpected trailing FJSP tokens")
    machines = tuple(
        RecoveryMachine(
            machine_id,
            f"M{machine_id}",
            frozenset(machine_categories[machine_id]),
        )
        for machine_id in range(1, num_machines + 1)
    )
    current = {
        category.category_id: frozenset(
            machine.machine_id
            for machine in machines
            if category.category_id in machine.basic_categories
        )
        for category in categories
    }
    return RecoveryInstance(
        instance_id,
        tuple(jobs),
        machines,
        tuple(categories),
        RecoveryCapabilityState(current, {}),
        0,
        notes=f"adapted from {source_type}; source={source_reference}",
        tags=(source_type, "ADAPTED_STANDARD_FJSP"),
    )


def parse_fjs_benchmark(
    path: str | Path,
    *,
    instance_id: str | None = None,
    source_reference: str = "",
) -> RecoveryInstance:
    """Parse the line-based Hurink/Brandimarte ``.fjs`` layout."""
    target = Path(path)
    lines = [
        line.strip() for line in target.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not lines:
        raise ValueError(f"{target}: empty FJS file")
    header = lines[0].split()
    if len(header) < 2:
        raise ValueError(f"{target}: invalid FJS header")
    num_jobs = int(header[0])
    num_machines = int(header[1])
    if len(lines) - 1 != num_jobs:
        raise ValueError(
            f"{target}: header declares {num_jobs} jobs, "
            f"found {len(lines) - 1} job lines"
        )
    canonical = " ".join((header[0], header[1], *lines[1:]))
    return parse_standard_fjsp_text(
        canonical,
        instance_id=instance_id or target.stem,
        source_reference=source_reference or str(target),
        source_type="PUBLIC_FJSP_ORIGINAL",
    )


def parse_ipps_file(
    path: str | Path,
    *,
    instance_id: str | None = None,
    category_mode: str = "shared",
) -> PublicIPPSParseResult:
    """Parse an ``.ipps`` OR/AND/JOIN instance into legal alternative routes."""
    if category_mode not in ("shared", "independent"):
        raise ValueError("category_mode must be 'shared' or 'independent'")
    target = Path(path)
    lines = [
        line.strip() for line in target.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not lines:
        raise ValueError(f"{target}: empty IPPS file")
    num_jobs, num_machines, num_nodes = map(int, lines[0].split())
    sections: dict[str, list[str]] = defaultdict(list)
    section = ""
    for line in lines[1:]:
        if line in ("out", "in", "info"):
            section = line
            continue
        if not section:
            raise ValueError(f"{target}: content before section header")
        sections[section].append(line)
    if set(sections) != {"out", "in", "info"}:
        raise ValueError(f"{target}: expected out/in/info sections")

    adjacency: dict[int, set[int]] = defaultdict(set)
    or_groups: dict[int, list[tuple[int, ...]]] = defaultdict(list)
    for line in sections["out"]:
        parts = line.split()
        source = int(parts[0])
        for part in parts[1:]:
            if part.startswith("("):
                group = tuple(
                    int(value) for value in part.strip("()").split(",")
                )
                if not group:
                    raise ValueError(f"{target}: empty OR group at {source}")
                or_groups[source].append(group)
                adjacency[source].update(group)
            else:
                adjacency[source].add(int(part))

    joins: dict[int, tuple[int, ...]] = {}
    for line in sections["in"]:
        parts = line.split()
        join = int(parts[0])
        tails = []
        for part in parts[1:]:
            if part.startswith("("):
                tails.extend(int(value) for value in part.strip("()").split(","))
            else:
                tails.append(int(part))
        joins[join] = tuple(tails)

    operations: dict[int, tuple[tuple[int, int], ...]] = {}
    job_blocks: list[dict[str, object]] = []
    seen_nodes: set[int] = set()
    current: dict[str, object] | None = None
    for line in sections["info"]:
        parts = line.split()
        node = int(parts[0])
        seen_nodes.add(node)
        kind = parts[1]
        if kind == "start":
            if current is not None:
                raise ValueError(f"{target}: nested start markers")
            current = {"start": node, "end": None, "operations": []}
            continue
        if kind == "end":
            if current is None:
                raise ValueError(f"{target}: end before start")
            current["end"] = node
            job_blocks.append(current)
            current = None
            continue
        if kind == "supernode":
            if current is not None:
                current["operations"].append(node)
            continue
        if current is None:
            raise ValueError(f"{target}: operation outside a job block")
        count = int(parts[1])
        values = list(map(int, parts[2:]))
        if len(values) != count * 2:
            raise ValueError(f"{target}: malformed processing options at {node}")
        options = tuple(
            (values[index], values[index + 1])
            for index in range(0, len(values), 2)
        )
        if any(
            not 1 <= machine_id <= num_machines or processing_time <= 0
            for machine_id, processing_time in options
        ):
            raise ValueError(f"{target}: invalid processing option at {node}")
        operations[node] = options
        current["operations"].append(node)  # type: ignore[union-attr]
    if current is not None:
        raise ValueError(f"{target}: job without end marker")
    if len(job_blocks) != num_jobs:
        raise ValueError(
            f"{target}: header says {num_jobs} jobs, found {len(job_blocks)}"
        )
    if seen_nodes != set(range(num_nodes)):
        missing = sorted(set(range(num_nodes)) - seen_nodes)
        extra = sorted(seen_nodes - set(range(num_nodes)))
        raise ValueError(
            f"{target}: node coverage mismatch; missing={missing}, extra={extra}"
        )

    category_by_machines: dict[tuple[int, ...], str] = {}
    category_ids = []
    machine_categories: dict[int, set[str]] = {
        machine_id: set() for machine_id in range(1, num_machines + 1)
    }
    category_by_operation: dict[int, str] = {}
    node_to_job = {
        node: job_id
        for job_id, block in enumerate(job_blocks, start=1)
        for node in block["operations"]
    }
    for node, options in operations.items():
        signature = tuple(sorted({machine for machine, _ in options}))
        if category_mode == "shared":
            category_id = category_by_machines.setdefault(
                signature, f"ipps_compat_{len(category_by_machines) + 1:03d}"
            )
        else:
            category_id = (
                f"ipps_independent_j{node_to_job[node]}_n{node}"
            )
        if category_id not in category_ids:
            category_ids.append(category_id)
        category_by_operation[node] = category_id
        for machine_id in signature:
            machine_categories[machine_id].add(category_id)

    join_checks = []
    jobs = []
    route_counts = {}
    for job_id, block in enumerate(job_blocks, start=1):
        start = int(block["start"])
        end = int(block["end"]) if block["end"] is not None else None
        component = set()
        queue = deque([start])
        while queue:
            node = queue.popleft()
            if node in component:
                continue
            component.add(node)
            queue.extend(adjacency.get(node, ()))
        component_or_groups = [
            (source, group)
            for source, groups in or_groups.items()
            if source in component
            for group in groups
            if all(target in component for target in group)
        ]
        selected_sets = set()
        for choice in itertools.product(*[
            group for _source, group in component_or_groups
        ]):
            chosen_or = {
                (source, target)
                for (source, _group), target in zip(
                    component_or_groups, choice
                )
            }
            reachable = set()
            work = [start]
            while work:
                node = work.pop()
                if node in reachable:
                    continue
                reachable.add(node)
                if node in or_groups:
                    for group in or_groups[node]:
                        selected = [
                            target for source, target in chosen_or
                            if source == node and target in group
                        ]
                        if selected:
                            work.extend(selected)
                else:
                    work.extend(adjacency.get(node, ()))
            real_nodes = frozenset(
                node for node in reachable if node in operations
            )
            if real_nodes:
                selected_sets.add(real_nodes)
        if not selected_sets:
            raise ValueError(f"{target}: job {job_id} has no legal OR selection")

        routes = []
        for route_index, selected in enumerate(
            sorted(selected_sets, key=lambda nodes: tuple(sorted(nodes))),
            start=1,
        ):
            selected_edges = [
                (before, after)
                for before in selected
                for after in adjacency.get(before, ())
                if after in selected
            ]
            indegree = {node: 0 for node in selected}
            for _before, after in selected_edges:
                indegree[after] += 1
            ready = sorted(node for node, degree in indegree.items() if degree == 0)
            order = []
            while ready:
                node = ready.pop(0)
                order.append(node)
                for before, after in selected_edges:
                    if before == node:
                        indegree[after] -= 1
                        if indegree[after] == 0:
                            ready.append(after)
                            ready.sort()
            if len(order) != len(selected):
                raise ValueError(f"{target}: selected route is cyclic")
            local_index = {
                node: index for index, node in enumerate(order, start=1)
            }
            route_operations = tuple(
                RecoveryOperation(
                    local_index[node],
                    category_by_operation[node],
                    operations[node],
                )
                for node in order
            )
            precedences = tuple(
                sorted({
                    (local_index[before], local_index[after])
                    for before, after in selected_edges
                })
            )
            routes.append(
                RecoveryRoute(
                    f"R{route_index:02d}",
                    route_operations,
                    label=f"IPPS job {job_id} route {route_index}",
                    precedences=precedences,
                )
            )
        jobs.append(RecoveryJob(job_id, tuple(routes)))
        route_counts[job_id] = len(routes)
        for join, tails in joins.items():
            if join not in component:
                continue
            for route in routes:
                original_nodes = {node for node in selected}
                selected_tails = sum(
                    1 for tail in tails if tail in original_nodes
                )
                if join in original_nodes and selected_tails != 1:
                    join_checks.append(
                        f"J{job_id}/{route.route_id}: JOIN {join} has "
                        f"{selected_tails} selected predecessors"
                    )

    machines = tuple(
        RecoveryMachine(
            machine_id,
            f"M{machine_id}",
            frozenset(machine_categories[machine_id]),
        )
        for machine_id in range(1, num_machines + 1)
    )
    categories = tuple(
        ProcessCategory(category_id, "IPPS", "MACHINE_SET")
        for category_id in category_ids
    )
    current = {
        category_id: frozenset(
            machine.machine_id
            for machine in machines
            if category_id in machine.basic_categories
        )
        for category_id in category_ids
    }
    instance = RecoveryInstance(
        instance_id or target.stem,
        tuple(jobs),
        machines,
        categories,
        RecoveryCapabilityState(current, {}),
        0,
        notes=f"adapted from original IPPS topology {target}",
        tags=(
            "PUBLIC_IPPS_ORIGINAL",
            "ADAPTED_IPPS_OR_JOIN",
            f"CATEGORY_MODE={category_mode}",
        ),
    )
    return PublicIPPSParseResult(
        instance,
        num_nodes,
        route_counts,
        tuple(join_checks),
        len(operations),
        sum(len(options) for options in operations.values()),
    )


def add_synthetic_qualification_extension(
    instance: RecoveryInstance,
    *,
    instance_id: str,
    recovery_limit: int = 2,
    source_note: str = "",
) -> tuple[RecoveryInstance, tuple[tuple[str, int], ...]]:
    """Move slower current qualifications to recoverable without changing tasks."""
    if recovery_limit < 0:
        raise ValueError("recovery_limit must be non-negative")
    current: dict[str, frozenset[int]] = {}
    recoverable: dict[str, frozenset[int]] = {}
    for category in instance.categories:
        category_id = category.category_id
        machines = sorted(
            instance.capability.currently_qualified_machines(category_id)
        )
        if not machines:
            current[category_id] = frozenset()
            recoverable[category_id] = (
                instance.capability.recoverable_machines(category_id)
            )
            continue

        def workload(machine_id: int) -> tuple[int, int]:
            relevant = [
                operation.processing_time(machine_id)
                for job in instance.jobs
                for route in job.routes
                for operation in route.operations
                if operation.category_id == category_id
                and machine_id in operation.machines
            ]
            return sum(relevant), len(relevant)

        ranked = sorted(
            machines,
            key=lambda machine_id: (
                workload(machine_id), -machine_id
            ),
            reverse=True,
        )
        keep = ranked[0]
        current[category_id] = frozenset({keep})
        newly_recoverable = frozenset(
            machine_id for machine_id in machines if machine_id != keep
        )
        recoverable[category_id] = (
            newly_recoverable
            | instance.capability.recoverable_machines(category_id)
        )
    all_recoverable = tuple(
        sorted(
            (category_id, machine_id)
            for category_id, machines in recoverable.items()
            for machine_id in machines
        )
    )
    selected = all_recoverable[:recovery_limit]
    extended = RecoveryInstance(
        instance_id,
        instance.jobs,
        instance.machines,
        instance.categories,
        RecoveryCapabilityState(current, recoverable),
        min(recovery_limit, len(all_recoverable)),
        notes=(
            instance.notes
            + "; SYNTHETIC_QUALIFICATION_EXTENSION"
            + (f"; {source_note}" if source_note else "")
        ),
        tags=instance.tags
        + ("SYNTHETIC_QUALIFICATION_EXTENSION",),
    )
    return extended, selected


def discover_local_benchmarks(root: str | Path) -> BenchmarkInventory:
    root = Path(root)
    entries: list[BenchmarkEntry] = []

    public_json = (
        root
        / "work"
        / "m3_recheck"
        / "public_instances"
        / "public_dataset.json"
    )
    public_docx = (
        root
        / "work"
        / "m3_recheck"
        / "public_instances"
        / "fifty_instances.docx"
    )
    if public_json.exists():
        payload = load_peng_public_dataset(public_json)
        summary = payload["summary"]
        entries.append(
            BenchmarkEntry(
                benchmark_id="PENG_2025_IPPS_TABLE_DATA",
                path=str(public_json.relative_to(root)),
                source_type="PUBLIC_ORIGINAL_OPERATION_TABLE",
                original_source=(
                    "https://github.com/PengZX1037/New_Instances_IPPS"
                ),
                version_or_instance=(
                    "20 parsed jobs; Job 1-20; "
                    f"{summary['total_operation_entries']} operation entries"
                ),
                sha256=_sha256(public_json),
                fixed_jobs_and_machines=True,
                operation_machine_times=True,
                legal_alternative_routes=False,
                current_qualifications=False,
                recoverable_qualifications=False,
                cross_job_shared_qualifications=False,
                usable_for_fjsp_validation=False,
                usable_for_route_selection=False,
                usable_for_qualification_recovery=False,
                notes=(
                    "Operation-level machine/time tables are parsed. "
                    "Appendix A OR/JOIN topology is image-only and was not "
                    "transcribed, so operation precedence and legal routes are "
                    "not yet available. No qualification layer is present."
                ),
            )
        )
    if public_docx.exists():
        entries.append(
            BenchmarkEntry(
                benchmark_id="PENG_2025_IPPS_SOURCE_DOCUMENT",
                path=str(public_docx.relative_to(root)),
                source_type="PUBLIC_ORIGINAL_DOCUMENT",
                original_source=(
                    "https://github.com/PengZX1037/New_Instances_IPPS"
                ),
                version_or_instance="Fifty complex IPPS instances document",
                sha256=_sha256(public_docx),
                fixed_jobs_and_machines=True,
                operation_machine_times=True,
                legal_alternative_routes=False,
                current_qualifications=False,
                recoverable_qualifications=False,
                cross_job_shared_qualifications=False,
                usable_for_fjsp_validation=False,
                usable_for_route_selection=False,
                usable_for_qualification_recovery=False,
                notes=(
                    "Source contains the original tables and OR topology "
                    "figures. The figures require supervised transcription."
                ),
            )
        )

    phase5_instances = root / "work" / "phase5_experiments" / "instances"
    if phase5_instances.exists():
        for path in sorted(phase5_instances.glob("*.json")):
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
                instance = payload.get("instance", {})
                statistics = payload.get("statistics", {})
                tags = instance.get("tags", [])
                if "PHASE5" not in tags:
                    continue
                entries.append(
                    BenchmarkEntry(
                        benchmark_id=f"SYNTH_PHASE5_{path.stem}",
                        path=str(path.relative_to(root)),
                        source_type="SYNTHETIC_GENERIC_MACHINING",
                        original_source="local phase-five generator",
                        version_or_instance=path.stem,
                        sha256=_sha256(path),
                        fixed_jobs_and_machines=True,
                        operation_machine_times=True,
                        legal_alternative_routes=True,
                        current_qualifications=True,
                        recoverable_qualifications=True,
                        cross_job_shared_qualifications=(
                            int(statistics.get("max_jobs_per_category", 0)) >= 2
                        ),
                        usable_for_fjsp_validation=True,
                        usable_for_route_selection=True,
                        usable_for_qualification_recovery=True,
                        notes=(
                            "Fully synthetic generic machining instance. "
                            "It is not a public or industrial qualification record."
                        ),
                    )
                )
            except (OSError, ValueError, json.JSONDecodeError):
                continue

    legacy_modules = (
        root / "j_rqs" / "instances.py",
        root / "j_rqs" / "instances_c.py",
        root / "j_rqs" / "instances_m4.py",
    )
    for path in legacy_modules:
        if not path.exists():
            continue
        entries.append(
            BenchmarkEntry(
                benchmark_id=f"HAND_BUILT_{path.stem}",
                path=str(path.relative_to(root)),
                source_type="HAND_BUILT_LOCAL",
                original_source="local thesis code",
                version_or_instance=path.stem,
                sha256=_sha256(path),
                fixed_jobs_and_machines=True,
                operation_machine_times=True,
                legal_alternative_routes=True,
                current_qualifications=True,
                recoverable_qualifications=True,
                cross_job_shared_qualifications=True,
                usable_for_fjsp_validation=True,
                usable_for_route_selection=True,
                usable_for_qualification_recovery=True,
                notes=(
                    "Small mechanism-test instances only; not external "
                    "benchmarks and not evidence of natural frequency."
                ),
            )
        )

    prior_generators = (
        (
            root / "j_rqs" / "generator_features_v2.py",
            "M3R_D2V2_GENERATOR_SOURCE",
            "feature-based routes, route templates, qualification environments",
        ),
        (
            root / "j_rqs" / "generator_d3d5_v2.py",
            "M3R_D3D5_GENERATOR_SOURCE",
            "bottleneck concentration, specialist/general fleet, qualification sparsity",
        ),
        (
            root / "j_rqs" / "generator_m5.py",
            "M5_CONVERTED_INSTANCE_SOURCE",
            "controlled sharing/substitution instances",
        ),
        (
            root / "j_rqs" / "instances_m4.py",
            "M4_MECHANISM_INSTANCE_SOURCE",
            "hand-built cross-job qualification dependency mechanism",
        ),
    )
    for path, benchmark_id, notes in prior_generators:
        if not path.exists():
            continue
        entries.append(
            BenchmarkEntry(
                benchmark_id=benchmark_id,
                path=str(path.relative_to(root)),
                source_type="PRIOR_PHASE_SYNTHETIC_GENERATOR",
                original_source="local thesis code",
                version_or_instance=path.stem,
                sha256=_sha256(path),
                fixed_jobs_and_machines=True,
                operation_machine_times=True,
                legal_alternative_routes=True,
                current_qualifications=True,
                recoverable_qualifications=True,
                cross_job_shared_qualifications=(
                    benchmark_id in (
                        "M5_CONVERTED_INSTANCE_SOURCE",
                        "M4_MECHANISM_INSTANCE_SOURCE",
                    )
                ),
                usable_for_fjsp_validation=True,
                usable_for_route_selection=True,
                usable_for_qualification_recovery=True,
                notes=notes + "; regenerate before use in the unified model",
            )
        )

    prior_summaries = (
        (
            root / "work" / "m3_recheck" / "d2" / "d2_instances.json",
            "M3R_D2_RESULT_SUMMARY",
            "D2 summary only; complete candidate operations are regenerated from D2V2 code",
        ),
        (
            root / "work" / "m3_recheck" / "d2v2" / "d2v2_instances.json",
            "M3R_D2V2_RESULT_SUMMARY",
            "D2V2 result data are derived from generator source and are not a public benchmark",
        ),
        (
            root / "work" / "m3_recheck" / "d3d5" / "d3d5_instances.json",
            "M3R_D3D5_RESULT_SUMMARY",
            "D3/D5 result data are derived from generator source and are not a public benchmark",
        ),
    )
    for path, benchmark_id, notes in prior_summaries:
        if not path.exists():
            continue
        entries.append(
            BenchmarkEntry(
                benchmark_id=benchmark_id,
                path=str(path.relative_to(root)),
                source_type="PRIOR_PHASE_RESULT_SUMMARY",
                original_source="local thesis synthetic experiments",
                version_or_instance=path.stem,
                sha256=_sha256(path),
                fixed_jobs_and_machines=True,
                operation_machine_times=False,
                legal_alternative_routes=False,
                current_qualifications=False,
                recoverable_qualifications=False,
                cross_job_shared_qualifications=False,
                usable_for_fjsp_validation=False,
                usable_for_route_selection=False,
                usable_for_qualification_recovery=False,
                notes=notes + "; use the generator source for full reconstruction",
            )
        )

    missing = []
    names = " ".join(entry.path.lower() for entry in entries)
    if "hurink" not in names:
        missing.append("Hurink FJSP benchmark set")
    if "brandimarte" not in names:
        missing.append("Brandimarte FJSP benchmark set")
    missing.append("machine-readable OR/JOIN topology for Peng Jobs 1-20")
    missing.append("public IPPS data with original qualification records")

    return BenchmarkInventory(
        workspace_root=str(root),
        entries=tuple(entries),
        missing_standard_families=tuple(missing),
        acquisition_notes=(
            "Peng 2025 repository: "
            "https://github.com/PengZX1037/New_Instances_IPPS",
            "Any qualification/cost layer added to Peng data must be labelled "
            "as a synthetic controlled extension.",
            "Hurink and Brandimarte standard sets can only be added after "
            "downloading a citable source and recording file hashes.",
            "No missing benchmark instance was reconstructed from memory.",
        ),
    )
