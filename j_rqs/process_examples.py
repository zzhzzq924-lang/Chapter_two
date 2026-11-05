"""Synthetic process knowledge used only for automated validation.

None of these rules is claimed to be industrial data.  They exercise the
knowledge-graph and partial-order interfaces with explicit, traceable facts.
"""

from __future__ import annotations

from .process_knowledge_graph import (
    FeatureDemand,
    JobDemand,
    MethodSpec,
    ProcessRuleSet,
    QualificationSpec,
)
from .recovery_model import ProcessCategory, RecoveryMachine


def synthetic_process_rules() -> ProcessRuleSet:
    categories = (
        ProcessCategory("cat_datum", "DRILLING", "DATUM_FEATURE"),
        ProcessCategory("cat_rough_turn", "TURNING", "ROT_ROUGH"),
        ProcessCategory("cat_finish_turn", "TURNING", "ROT_FINISH"),
        ProcessCategory("cat_grind_rot", "GRINDING", "ROT_PRECISION"),
        ProcessCategory("cat_alt_mill_rot", "MILLING", "ROT_FINISH_ALT"),
        ProcessCategory("cat_rough_mill", "MILLING", "SURFACE_ROUGH"),
        ProcessCategory("cat_finish_mill", "MILLING", "SURFACE_FINISH"),
        ProcessCategory("cat_hole_drill", "DRILLING", "HOLE_FINISH"),
    )
    methods = (
        MethodSpec(
            "m_datum_drill", "Datum drill", "cat_datum", frozenset({"DATUM"}),
            3, 3,
        ),
        MethodSpec(
            "m_rough_turn", "Rough turn", "cat_rough_turn",
            frozenset({"ROT"}), 3, 3,
            frozenset({"STEEL", "CAST_IRON"}),
        ),
        MethodSpec(
            "m_finish_turn", "Finish turn", "cat_finish_turn",
            frozenset({"ROT"}), 2, 2,
            frozenset({"STEEL"}), ("m_rough_turn",),
        ),
        MethodSpec(
            "m_grind_rot", "Precision grind", "cat_grind_rot",
            frozenset({"ROT"}), 1, 1,
            frozenset({"STEEL"}), ("m_finish_turn",),
        ),
        MethodSpec(
            "m_alt_mill_rot", "Alternative finish mill", "cat_alt_mill_rot",
            frozenset({"ROT"}), 2, 2,
            frozenset({"STEEL"}), ("m_rough_turn",),
        ),
        MethodSpec(
            "m_rough_mill", "Rough mill", "cat_rough_mill",
            frozenset({"SLOT", "FLAT"}), 3, 3,
        ),
        MethodSpec(
            "m_finish_mill", "Finish mill", "cat_finish_mill",
            frozenset({"SLOT", "FLAT"}), 2, 2,
            prerequisites=("m_rough_mill",),
        ),
        MethodSpec(
            "m_hole_drill", "Finished hole", "cat_hole_drill",
            frozenset({"HOLE"}), 2, 2,
        ),
    )
    machines = (
        RecoveryMachine(1, "M1-datum-turn",
                        frozenset({"cat_datum", "cat_rough_turn"})),
        RecoveryMachine(2, "M2-finish-grind-alt",
                        frozenset({"cat_finish_turn", "cat_grind_rot",
                                   "cat_alt_mill_rot"})),
        RecoveryMachine(3, "M3-rough-finish-mill",
                        frozenset({"cat_rough_mill", "cat_finish_mill"})),
        RecoveryMachine(4, "M4-rough-finish-mill",
                        frozenset({"cat_rough_mill", "cat_finish_mill"})),
        RecoveryMachine(5, "M5-recoverable-finish",
                        frozenset({"cat_finish_turn", "cat_grind_rot"})),
        RecoveryMachine(6, "M6-hole", frozenset({"cat_hole_drill"})),
    )
    qualifications = (
        QualificationSpec("cat_datum", 1, True, False),
        QualificationSpec("cat_rough_turn", 1, True, False),
        QualificationSpec("cat_finish_turn", 2, True, False),
        QualificationSpec("cat_finish_turn", 5, False, True),
        QualificationSpec("cat_grind_rot", 2, True, False),
        QualificationSpec("cat_grind_rot", 5, False, True),
        QualificationSpec("cat_alt_mill_rot", 2, True, False),
        QualificationSpec("cat_rough_mill", 3, True, False),
        QualificationSpec("cat_rough_mill", 4, True, False),
        QualificationSpec("cat_finish_mill", 3, True, False),
        QualificationSpec("cat_finish_mill", 4, True, False),
        QualificationSpec("cat_hole_drill", 6, True, False),
    )
    machine_times = (
        ("m_datum_drill", 1, 2),
        ("m_rough_turn", 1, 4),
        ("m_finish_turn", 2, 3),
        ("m_finish_turn", 5, 1),
        ("m_grind_rot", 2, 2),
        ("m_grind_rot", 5, 1),
        ("m_alt_mill_rot", 2, 4),
        ("m_rough_mill", 3, 3),
        ("m_rough_mill", 4, 3),
        ("m_finish_mill", 3, 2),
        ("m_finish_mill", 4, 2),
        ("m_hole_drill", 6, 2),
    )
    return ProcessRuleSet(
        categories=categories,
        methods=methods,
        machines=machines,
        qualifications=qualifications,
        machine_times=machine_times,
        method_precedences=(("m_datum_drill", "m_rough_mill"),),
    )


def synthetic_end_to_end_job() -> JobDemand:
    return JobDemand(
        job_id=1,
        features=(
            FeatureDemand("f_rot", "ROT", precision_grade=2, surface_grade=2,
                          material="STEEL"),
            FeatureDemand("f_slot", "SLOT", precision_grade=2, surface_grade=2,
                          material="STEEL"),
        ),
    )
