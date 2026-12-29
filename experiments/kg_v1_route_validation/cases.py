"""Synthetic process data. No route, job-specific answer or schedule as input."""
from copy import deepcopy


def feature(kind, choices, grade=2, material="钢", surface=2):
    return dict(kind=kind, choices=choices.split(), grade=grade, material=material, surface=surface)


def op(name, kind, category, times, requires="", grade=2, material="", surface=2):
    return dict(name=name, kind=kind, category=category, times=times, requires=requires.split(),
                grade=grade, material=material, surface=surface)


def case(title, features, methods, machines, before=(), conflicts=()):
    # A listed machine/category pair denotes basic capability, including U.
    return dict(title=title, features=features, methods=methods,
                machines={i: row for i, row in enumerate(machines, 1)},
                before=list(before), conflicts=list(conflicts))


def cases():
    base = case("精孔加工方法选择", {"F11": feature("精孔", "D R L")}, {
        "D": op("精镗", "精孔", "镗", {1: 12}),
        "R": op("精铰", "精孔", "铰", {2: 9}),
        "L": op("普通钻削", "精孔", "钻", {2: 5}, grade=3),
    }, [{"镗": "A"}, {"铰": "H", "钻": "A"}])

    blade = case("航空叶片类零件", {
        "F11": feature("定位基准", "D", material="钛合金"),
        "F12": feature("叶身型面", "A B", material="钛合金"),
        "F13": feature("叶根连接结构", "R", material="钛合金"),
    }, {
        "D": op("定位基准加工", "定位基准", "r1", {1: 6, 3: 5}),
        "A0": op("叶身粗加工", "叶身型面", "r2", {2: 14, 3: 12}, grade=3),
        "A": op("叶身精加工（方法A）", "叶身型面", "r4", {2: 13, 3: 10}, "A0"),
        "B0": op("方法B前置成形", "叶身型面", "r5", {3: 9}, grade=3),
        "B": op("叶身精加工（方法B）", "叶身型面", "r4", {2: 15}, "B0"),
        "R": op("叶根加工", "叶根连接结构", "r3", {1: 11, 2: 8}),
    }, [{"r1": "A", "r3": "A"}, {"r2": "A", "r3": "H", "r4": "A"},
        {"r1": "H", "r2": "U", "r4": "A", "r5": "H"}],
        [("D", "A0"), ("D", "B0"), ("A", "R"), ("B", "R")])

    plate = case("支座基面与孔槽偏序", {
        "F11": feature("基面", "D"), "F12": feature("安装孔", "H K"),
        "F13": feature("定位槽", "S T"),
    }, {
        "D": op("铣基面", "基面", "平铣", {1: 6}),
        "H": op("钻安装孔", "安装孔", "钻", {2: 8}),
        "K": op("螺旋铣孔", "安装孔", "轮廓铣", {3: 6}),
        "S": op("铣槽", "定位槽", "轮廓铣", {3: 12, 4: 9}),
        "T": op("插槽", "定位槽", "插", {4: 10}),
    }, [{"平铣": "A"}, {"钻": "A"}, {"轮廓铣": "H"}, {"轮廓铣": "U", "插": "A"}],
        [("D", m) for m in ("H", "K", "S", "T")])

    bush = case("衬套内孔与端面资源筛选", {
        "F11": feature("端面", "E"), "F12": feature("内孔", "G H T"),
    }, {
        "E": op("车端面", "端面", "车", {1: 7, 2: 9}),
        "G": op("内圆磨", "内孔", "磨", {3: 8}),
        "H": op("珩磨", "内孔", "珩", {4: 6}),
        "T": op("精车内孔", "内孔", "车", {1: 9, 2: 8}),
    }, [{"车": "A"}, {"车": "U"}, {"磨": "H"}, {"珩": "U"}, {"磨": "A"}],
        [("E", m) for m in ("G", "H", "T")])

    housing = case("壳体多层精加工与装夹约束", {
        "F11": feature("底面", "D"), "F12": feature("轴承孔", "G H"),
        "F13": feature("油槽", "S T"), "F14": feature("密封面", "P Q W"),
    }, {
        "D": op("底面加工", "底面", "平铣", {1: 9, 2: 8}),
        "B0": op("钻底孔", "轴承孔", "钻", {2: 7}, grade=3),
        "B1": op("半精镗", "轴承孔", "镗", {3: 8}, "B0", grade=3),
        "G": op("精磨轴承孔", "轴承孔", "磨", {4: 14}, "B1"),
        "H": op("精镗轴承孔", "轴承孔", "镗", {3: 16}, "B0"),
        "S": op("油槽铣削", "油槽", "槽铣", {1: 7}),
        "T": op("油槽插削", "油槽", "插", {5: 6}),
        "P": op("密封面磨削", "密封面", "磨", {4: 10, 6: 7}),
        "Q": op("密封面精铣", "密封面", "平铣", {2: 9}),
        "W": op("密封面研磨", "密封面", "研", {6: 8}),
    }, [{"平铣": "A", "槽铣": "A"}, {"平铣": "H", "钻": "A"}, {"镗": "H"},
        {"磨": "A"}, {"插": "H"}, {"磨": "U", "研": "U"}],
        [("D", "B0"), ("D", "S"), ("D", "T"), ("D", "P"), ("D", "Q"),
         ("D", "W"), ("S", "G"), ("G", "Q"), ("Q", "S")], [("H", "T")])
    return {f"KG{i:02d}": deepcopy(data)
            for i, data in enumerate([base, blade, plate, bush, housing], 1)}
