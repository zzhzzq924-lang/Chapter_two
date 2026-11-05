"""The approved process-class catalogue.

A machine's capability is the set of ``(family, feature_class)`` pairs it explicitly
declares.  Two attributes matching independently (family here, class there) never grants
capability: only an approved pair does.  This module is the single source of truth for
which pairs exist, their quality grade and which machine types may declare them.
"""

from __future__ import annotations

# approved process classes: family/class -> achievable quality grade (1 = finest)
APPROVED_CLASSES: dict[str, int] = {
    "TURNING/ROT_R": 3,
    "TURNING/ROT_S": 2,
    "TURNING/THREAD_F": 2,
    "MILLING/SLOT_R": 3,
    "MILLING/SLOT_S": 2,
    "MILLING/SLOT_F": 1,
    "MILLING/FLAT_R": 3,
    "MILLING/FLAT_S": 2,
    "MILLING/FLAT_F": 1,
    "DRILLING/HOLE_R": 3,
    "DRILLING/HOLE_F": 2,
    "GRINDING/ROT_F": 1,
    "GRINDING/FLAT_F": 1,
}

# which machine types may declare which classes (specialist vs general equipment)
MACHINE_TYPE_CLASSES: dict[str, tuple[str, ...]] = {
    "LATHE": ("TURNING/ROT_R", "TURNING/ROT_S", "TURNING/THREAD_F", "DRILLING/HOLE_R"),
    "LATHE_FINE": ("TURNING/ROT_R", "TURNING/ROT_S", "TURNING/THREAD_F"),
    "MILL": ("MILLING/SLOT_R", "MILLING/SLOT_S", "MILLING/SLOT_F",
             "MILLING/FLAT_R", "MILLING/FLAT_S", "MILLING/FLAT_F", "DRILLING/HOLE_R"),
    "MC": ("TURNING/ROT_R", "TURNING/ROT_S", "TURNING/THREAD_F",
           "MILLING/SLOT_R", "MILLING/SLOT_S", "MILLING/SLOT_F",
           "MILLING/FLAT_R", "MILLING/FLAT_S", "MILLING/FLAT_F",
           "DRILLING/HOLE_R", "DRILLING/HOLE_F"),
    "GRINDER": ("GRINDING/ROT_F", "GRINDING/FLAT_F", "MILLING/FLAT_F"),
    "DRILL": ("DRILLING/HOLE_R", "DRILLING/HOLE_F"),
}

# families each machine type can physically work in (used only for time factors)
TYPE_FAMILY_FACTOR: dict[str, dict[str, float]] = {
    "LATHE": {"TURNING": 1.0, "DRILLING": 1.8},
    "LATHE_FINE": {"TURNING": 0.9, "DRILLING": 2.0},
    "MILL": {"MILLING": 1.0, "DRILLING": 1.5},
    "MC": {"TURNING": 1.5, "MILLING": 1.4, "DRILLING": 1.3},
    "GRINDER": {"GRINDING": 1.0, "MILLING": 1.9},
    "DRILL": {"DRILLING": 1.0},
}


def declared_pairs(machine_type: str) -> frozenset[tuple[str, str]]:
    return frozenset(
        tuple(class_id.split("/")) for class_id in MACHINE_TYPE_CLASSES[machine_type]
    )


def families_of(machine_type: str) -> frozenset[str]:
    return frozenset(f for f, _c in declared_pairs(machine_type))


def classes_of(machine_type: str) -> frozenset[str]:
    return frozenset(c for _f, c in declared_pairs(machine_type))


def grade_of(class_id: str) -> int:
    return APPROVED_CLASSES[class_id]


# alias used by the D3/D5 builders
GRADE_BY_CLASS = APPROVED_CLASSES


def catalogue_audit() -> dict:
    """Check that every declared pair is approved and the projections are consistent."""
    problems = []
    for machine_type, class_ids in MACHINE_TYPE_CLASSES.items():
        for class_id in class_ids:
            if class_id not in APPROVED_CLASSES:
                problems.append(f"{machine_type} declares unapproved class {class_id}")
    for class_id in APPROVED_CLASSES:
        if not any(class_id in classes for classes in MACHINE_TYPE_CLASSES.values()):
            problems.append(f"approved class {class_id} is declared by no machine type")
    return {"problems": problems, "classes": len(APPROVED_CLASSES),
            "machine_types": len(MACHINE_TYPE_CLASSES)}
