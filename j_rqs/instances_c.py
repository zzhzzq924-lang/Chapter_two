"""M3-R Task 2: hand-built mechanism instances C1-C5.

Each instance carries explicit process semantics (recipe = family + feature class),
physical compatibility (derived from the machine capability envelope), deterministic
qualification costs and legal routes.  All are small enough to be solved exhaustively,
so every claim can be checked against the true optimum rather than an incumbent.
"""

from __future__ import annotations

from .instances import make_instance

TURN = ("TURN", "LATHE", ("TURNING",), ("ROT_SURFACE",), 1)
TURN2 = ("TURN2", "LATHE", ("TURNING",), ("ROT_SURFACE",), 1)
TURN3 = ("TURN3", "LATHE", ("TURNING",), ("ROT_SURFACE",), 1)
TURN4 = ("TURN4", "LATHE", ("TURNING",), ("ROT_SURFACE",), 1)
TURN_MILL = ("T-M", "MACHINING_CENTER", ("TURNING", "MILLING"),
             ("ROT_SURFACE", "SLOT"), 1)
MILL_ONLY = ("MILL", "MILL", ("MILLING",), ("SLOT",), 1)


def c1_strict_complementarity():
    """C1 -- strict complementarity between two qualifications (no sharing, no routes).

    Job 1 and job 2 use different bottleneck machines, so neither qualification alone
    can shorten the makespan; both together halve it (10 -> 5).
    """
    return make_instance(
        "C1_strict_complementarity",
        machines={1: TURN, 2: TURN2, 3: TURN3, 4: TURN4},
        recipes=[("rA", "TURNING", "ROT_SURFACE"),
                 ("rB", "TURNING", "ROT_SURFACE")],
        routes={
            1: [("R1", [("rA", [(1, 10), (3, 5)])])],
            2: [("R1", [("rB", [(2, 10), (4, 5)])])],
        },
        eligible={"rA": [1], "rB": [2]},
        qualifiable={"rA": {3: 1}, "rB": {4: 1}},
        budget=2,
        notes="no activation 10; one activation 10; both activations 5",
        tags=("C1", "COMPLEMENTARITY"),
    )


def c2_qualification_switches_route():
    """C2 -- activating one qualification changes the optimal route choice.

    Job 2 occupies M1 for 8 time units.  Route A of job 1 is short but must wait for
    M1; route B avoids M1 but is longer.  Qualifying (rA, M3) makes route A strictly
    better, and both optima are unique (so the switch holds in *every* optimal solution).
    """
    return make_instance(
        "C2_qualification_switches_route",
        machines={1: TURN, 2: MILL_ONLY, 3: TURN_MILL},
        recipes=[
            ("rA", "TURNING", "ROT_SURFACE"),
            ("rC", "MILLING", "SLOT"),
            ("rD", "TURNING", "ROT_SURFACE"),
        ],
        routes={
            1: [
                ("RA", [("rA", [(1, 4), (3, 1)])]),
                ("RB", [("rC", [(2, 9)])]),
            ],
            2: [("R1", [("rD", [(1, 8)])])],
        },
        eligible={"rA": [1], "rC": [2], "rD": [1]},
        qualifiable={"rA": {3: 2}, "rC": {3: 4}, "rD": {3: 6}},
        budget=2,
        notes="B=0 optimum 9 with route RB; B=2 optimum 8 with route RA",
        tags=("C2", "ROUTE_SWITCH"),
    )


def c3_shared_qualification(alternative_time: int = 2):
    """C3 -- one activation serves three jobs (positive) or nothing (negative twin).

    ``alternative_time`` = 2 gives the positive case (18 -> 6: one activation serves all
    three jobs).  ``alternative_time`` = 18 gives the negative counterexample: the same
    shared capability is available at the same price, but because the alternative machine
    is no faster than the bottleneck itself, activating it cannot improve the makespan
    (18 -> 18).  Note that an *equal* alternative (6) already helps, because it halves
    the load -- so the negative case needs an alternative that is slow enough that
    splitting the load does not pay either.
    """
    tag = "POS" if alternative_time < 6 else "NEG"
    return make_instance(
        f"C3_shared_qualification_{tag}",
        machines={1: TURN, 2: TURN2},
        recipes=[("rS", "TURNING", "ROT_SURFACE")],
        routes={
            job: [("R1", [("rS", [(1, 6), (2, alternative_time)])])]
            for job in (1, 2, 3)
        },
        eligible={"rS": [1]},
        qualifiable={"rS": {2: 2}},
        budget=2,
        notes=f"alternative machine time {alternative_time}; one activation, three jobs",
        tags=("C3", tag),
    )


def c4_qualification_vs_route_substitutes():
    """C4 -- a route switch and a qualification are substitutes.

    The route switch (free) and the qualification (cost 2) both reach Cmax 8, and the
    qualified route alone is worse (12) than the route switch, so the qualification's
    value is zero when routes are free and 4 when the route is frozen.
    """
    return make_instance(
        "C4_qualification_vs_route",
        machines={1: TURN, 2: MILL_ONLY, 3: TURN_MILL},
        recipes=[
            ("rA", "TURNING", "ROT_SURFACE"),
            ("rC", "MILLING", "SLOT"),
            ("rD", "TURNING", "ROT_SURFACE"),
        ],
        routes={
            1: [
                ("RA", [("rA", [(1, 4), (3, 1)])]),
                ("RB", [("rC", [(2, 6)])]),
            ],
            2: [("R1", [("rD", [(1, 8)])])],
        },
        eligible={"rA": [1], "rC": [2], "rD": [1]},
        qualifiable={"rA": {3: 2}, "rC": {3: 4}, "rD": {3: 6}},
        budget=2,
        notes="route switch reaches 8 at cost 0; qualification reaches 8 at cost 2",
        tags=("C4", "SUBSTITUTES"),
    )


def c5_joint_route_qualification():
    """C5 -- improvement needs a route switch *and* a shared qualification together.

    Job A occupies M1.  Jobs B and C each have a short route R1 that must queue on M1
    behind A, and a longer route R2 on M2.  With no qualification both prefer R2
    (Cmax 16, unique route combination).  Activating the *shared* capability (rS, M3)
    without switching routes changes nothing (rS is not used by R2); switching routes
    without the capability is worse.  Together they reach Cmax 8.
    """
    return make_instance(
        "C5_joint_route_qualification",
        machines={1: TURN, 2: MILL_ONLY, 3: TURN_MILL},
        recipes=[
            ("rA", "TURNING", "ROT_SURFACE"),
            ("rS", "TURNING", "ROT_SURFACE"),
            ("rB2", "MILLING", "SLOT"),
            ("rC2", "MILLING", "SLOT"),
        ],
        routes={
            1: [("R1", [("rA", [(1, 6)])])],
            2: [
                ("R1", [("rS", [(1, 12), (3, 1)])]),
                ("R2", [("rB2", [(2, 8)])]),
            ],
            3: [
                ("R1", [("rS", [(1, 12), (3, 1)])]),
                ("R2", [("rC2", [(2, 8)])]),
            ],
        },
        eligible={"rA": [1], "rS": [1], "rB2": [2], "rC2": [2]},
        qualifiable={"rA": {3: 5}, "rS": {3: 3}, "rB2": {3: 6}, "rC2": {3: 6}},
        budget=3,
        notes=(
            "no qualification 16 (both on R2, unique); qualification with frozen routes "
            "16; route switch without qualification 16; joint (R1 + (rS,M3)) 8"
        ),
        tags=("C5", "JOINT"),
    )


ALL_C = {
    "C1": c1_strict_complementarity,
    "C2": c2_qualification_switches_route,
    "C3_POS": lambda: c3_shared_qualification(2),
    "C3_NEG": lambda: c3_shared_qualification(18),
    "C3_EQ": lambda: c3_shared_qualification(6),
    "C4": c4_qualification_vs_route_substitutes,
    "C5": c5_joint_route_qualification,
}
