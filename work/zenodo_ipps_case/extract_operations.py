"""Extract the selected Zenodo IPPS operation tables into traceable JSON/CSV."""

from __future__ import annotations

import csv
import hashlib
import json
import re
import shutil
from decimal import Decimal
from pathlib import Path

import fitz


ROOT = Path(__file__).parent
SOURCE = Path(r"D:\河海研究生\大论文\第二章\实例\1")
DATA = ROOT / "data"
SOURCE_COPY = ROOT / "source_pdfs"
JOB_FILES = {1: "job_1.pdf", 2: "job_2.pdf", 3: "job_7.pdf", 4: "job_8.pdf", 5: "job_10.pdf"}
CATALOG_FILE = "Alternative Machines and Tools.pdf"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _nonempty(lines: list[str], start: int) -> tuple[list[str], int]:
    values: list[str] = []
    index = start
    while index < len(lines) and len(values) < 5:
        value = lines[index].strip()
        index += 1
        if value:
            values.append(value)
    return values, index


def parse_job(job_id: int, path: Path) -> list[dict]:
    document = fitz.open(path)
    text = document[0].get_text()
    lines = [line.strip() for line in text.splitlines()]
    current_feature: str | None = None
    records: list[dict] = []
    index = 0
    while index < len(lines):
        line = lines[index]
        feature_match = re.fullmatch(r"F\d+", line)
        if feature_match:
            current_feature = line
            index += 1
            continue
        operation_match = re.fullmatch(r"o(\d+)", line)
        if not operation_match:
            index += 1
            continue
        values, next_index = _nonempty(lines, index + 1)
        if len(values) != 5:
            raise ValueError(f"{path.name}: incomplete row after {line}: {values}")
        operation_type, machine_text, tool_text, tad, time_text = values
        machine_ids = [int(value) for value in re.findall(r"M(\d+)", machine_text)]
        tool_ids = [int(value) for value in re.findall(r"T(\d+)", tool_text)]
        time_match = re.fullmatch(r"t(\d+)=\[(.*)\]", time_text)
        if not machine_ids or not time_match:
            raise ValueError(f"{path.name}: cannot parse operation row {line}: {values}")
        times = [str(Decimal(value.strip())) for value in time_match.group(2).split(",")]
        if int(time_match.group(1)) != int(operation_match.group(1)):
            raise ValueError(f"{path.name}: operation/time identifier mismatch: {values}")
        if len(times) == len(machine_ids):
            mapping_status = "one_time_per_machine"
            machine_tool_times = {
                str(machine): [{"tool_id": tool_ids[0] if tool_ids else None, "seconds": times[pos]}]
                for pos, machine in enumerate(machine_ids)
            }
        elif len(times) == len(machine_ids) * len(tool_ids):
            mapping_status = "machine_major_order_inferred"
            machine_tool_times = {}
            cursor = 0
            for machine in machine_ids:
                machine_tool_times[str(machine)] = []
                for tool in tool_ids:
                    machine_tool_times[str(machine)].append({"tool_id": tool, "seconds": times[cursor]})
                    cursor += 1
        else:
            mapping_status = "UNRESOLVED_LENGTH_MISMATCH"
            machine_tool_times = {}
        records.append({
            "job_id": job_id,
            "source_job": f"JOB {job_id if job_id < 3 else {3: 7, 4: 8, 5: 10}[job_id]}",
            "feature_id": current_feature,
            "operation_id": f"o{operation_match.group(1)}",
            "operation_type": operation_type,
            "machine_ids": machine_ids,
            "tool_ids": tool_ids,
            "tool_access_direction": tad,
            "processing_times_seconds": times,
            "machine_tool_times": machine_tool_times,
            "mapping_status": mapping_status,
            "source": {"file": path.name, "page": 1, "time_label": time_text},
        })
        index = next_index
    if not records:
        raise ValueError(f"No operation rows extracted from {path}")
    return records


def parse_catalog(path: Path) -> dict:
    lines = [line.strip() for line in fitz.open(path)[0].get_text().splitlines() if line.strip()]
    machines: dict[str, str] = {}
    tools: dict[str, str] = {}
    section: str | None = None
    for line in lines:
        if line == "Alternative Machine Tools":
            section = "machines"
            continue
        if line == "Alternative Tools":
            section = "tools"
            continue
        match = re.match(r"^(M|T)(\d+)\s+(.+)$", line)
        if not match or section is None:
            continue
        key = f"{match.group(1)}{match.group(2)}"
        if section == "machines" and key.startswith("M"):
            machines[key] = match.group(3)
        elif section == "tools" and key.startswith("T"):
            tools[key] = match.group(3)
    return {"machines": machines, "tools": tools, "source_file": path.name, "source_page": 1}


def main() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    SOURCE_COPY.mkdir(parents=True, exist_ok=True)
    required = [SOURCE / name for name in [*JOB_FILES.values(), CATALOG_FILE]]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing source PDFs: " + ", ".join(missing))
    for path in required:
        shutil.copy2(path, SOURCE_COPY / path.name)
    jobs = {str(job_id): parse_job(job_id, SOURCE / filename) for job_id, filename in JOB_FILES.items()}
    catalog = parse_catalog(SOURCE / CATALOG_FILE)
    source_manifest = []
    for path in required:
        source_manifest.append({"file": path.name, "bytes": path.stat().st_size, "md5": md5(path), "sha256": sha256(path)})
    (DATA / "original_operations.json").write_text(json.dumps({"jobs": jobs, "source_manifest": source_manifest}, indent=2, ensure_ascii=False), encoding="utf-8")
    (DATA / "machine_catalog.json").write_text(json.dumps(catalog, indent=2, ensure_ascii=False), encoding="utf-8")
    mapping_rows = []
    for rows in jobs.values():
        for row in rows:
            for machine_id, entries in row["machine_tool_times"].items():
                for entry in entries:
                    mapping_rows.append({"job_id": row["job_id"], "operation_id": row["operation_id"], "machine_id": machine_id, "tool_id": entry["tool_id"], "processing_time_seconds": entry["seconds"], "source_file": row["source"]["file"], "source_page": row["source"]["page"], "mapping_status": row["mapping_status"]})
    with (DATA / "source_mapping.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(mapping_rows[0]))
        writer.writeheader()
        writer.writerows(mapping_rows)
    print(json.dumps({"jobs": {key: len(value) for key, value in jobs.items()}, "source_manifest": source_manifest}, ensure_ascii=False))


if __name__ == "__main__":
    main()
