"""Probe local public benchmark dimensions without running optimisation."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from j_rqs.benchmark_adapters import parse_fjs_benchmark, parse_ipps_file
from j_rqs.qualification_data_generator import (
    build_ipps_primary_qualification_model,
    build_omega_hurink_qualification_layer,
)


HURINK = Path(
    r"D:\河海研究生\大论文\第二章\代码"
    r"\Job_Shop_Scheduling_Benchmark_Environments_and_Instances-main"
    r"\data\fjsp\hurink"
)
IPPS = Path(r"D:\河海研究生\大论文\第二章\ipps-drl-main")


def main() -> None:
    rows: dict[str, list[dict]] = {"hurink": [], "kim": []}
    for index in range(1, 11):
        name = f"la{index:02d}.fjs"
        sdata = HURINK / "sdata" / name
        for family in ("edata", "rdata", "vdata"):
            flexible = HURINK / family / name
            build = build_omega_hurink_qualification_layer(
                sdata,
                flexible,
                recovery_limit=3,
                instance_id=f"PROBE_{family}_{index:02d}",
            )
            rows["hurink"].append({
                "name": f"la{index:02d}",
                "family": family,
                "jobs": build.instance.num_jobs,
                "machines": build.instance.num_machines,
                "operations": sum(
                    len(route.operations)
                    for job in build.instance.jobs
                    for route in job.routes
                ),
                "categories": len(build.instance.categories),
                "recoverable_pairs": len(build.qualifiable_pairs),
            })
    for index in range(1, 11):
        path = (
            IPPS
            / "data"
            / "test"
            / "kim"
            / "problem"
            / f"problem{index:02d}.ipps"
        )
        parsed = parse_ipps_file(
            path,
            instance_id=f"PROBE_KIM{index:02d}",
            category_mode="independent",
        )
        independent = build_ipps_primary_qualification_model(
            path,
            category_mode="independent",
            recovery_limit=3,
            instance_id=f"PROBE_KIM{index:02d}_IND",
        )
        shared = build_ipps_primary_qualification_model(
            path,
            category_mode="shared",
            recovery_limit=3,
            instance_id=f"PROBE_KIM{index:02d}_SHARED",
        )
        rows["kim"].append({
            "name": f"Kim{index:02d}",
            "jobs": parsed.instance.num_jobs,
            "machines": parsed.instance.num_machines,
            "routes": sum(len(job.routes) for job in parsed.instance.jobs),
            "operations": sum(
                len(route.operations)
                for job in parsed.instance.jobs
                for route in job.routes
            ),
            "real_operations": parsed.real_operation_count,
            "candidate_options": parsed.candidate_option_count,
            "join_errors": len(parsed.join_checks),
            "independent_categories": len(independent.instance.categories),
            "shared_categories": len(shared.instance.categories),
            "recoverable_pairs": len(shared.qualifiable_pairs),
        })
    output = Path(__file__).with_name("input_probe.json")
    output.write_text(
        json.dumps(rows, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(
        {
            "hurink_cases": len(rows["hurink"]),
            "kim_cases": len(rows["kim"]),
            "output": str(output),
        },
        ensure_ascii=False,
    ))


if __name__ == "__main__":
    main()
