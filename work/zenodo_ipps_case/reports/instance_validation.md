# Instance structural validation

{
  "status": "PASS",
  "solver_called": false,
  "checks": {
    "job_count": true,
    "machine_count": true,
    "route_count_positive": true,
    "operation_machines_legal": true,
    "processing_times_positive_integer": true,
    "precedence_dag": true,
    "machine_basic_capability": true,
    "qualification_current_recoverable_disjoint": true,
    "recovery_limit_B1": true,
    "roundtrip_hash_stable": true,
    "graph_roundtrip": true
  },
  "issues": [],
  "instance_hash": "a1777103c06806e37276388f641014a665c9de4573cf3b89bb204869a8335a90",
  "graph_metadata": {
    "instance_id": "ZENODO_IPPS_5JOB_MACH8_B1",
    "origin": "instance_snapshot",
    "instance_notes": "Derived from Zenodo 10.5281/zenodo.15131252. Process and time facts are source-derived; qualification states and B=1 are simulated. Multi-tool vectors use the documented machine-major source-order rule and select the shortest legal tool per machine.",
    "instance_tags": [
      "ZENODO",
      "IPPS",
      "SIMULATED_QUALIFICATIONS",
      "SOURCE_NETWORKS"
    ],
    "recovery_limit": 1,
    "qualification_semantics": "as supplied by instance; consult notes/tags for synthetic provenance",
    "dynamic_solution_included": false,
    "upstream_rule_reconstruction": "NOT_AVAILABLE_FROM_RECOVERY_INSTANCE"
  }
}

This is a structure-only validation. No scheduling feasibility or optimization solve was run.
