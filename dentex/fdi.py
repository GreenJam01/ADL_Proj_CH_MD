# Квадранты

from ast import Dict, List, Tuple


quadrants = (1, 2, 3, 4)

quadrant_names = (
    "Q1 upper-right",
    "Q2 upper-left",
    "Q3 lower-left",
    "Q4 lower-right",
)


# Позиции

positions = (1, 2, 3, 4, 5, 6, 7, 8)

position_names = (
    "central incisor",
    "lateral incisor",
    "canine",
    "first premolar",
    "second premolar",
    "first molar",
    "second molar",
    "third molar",
)

# Болезни

disease_class_names = (
    "Impacted",
    "Caries",
    "Periapical Lesion",
    "Deep Caries",
)

teeth_num = 32

fdi_numbers = tuple(q * 10 + p for q in quadrants for p in positions)

tooth_strings = tuple(str(n) for n in fdi_numbers)
FDI_NUMBERS = tuple(
    q * 10 + p for q in quadrants for p in positions
)
TOOTH_CLASS_NAMES = tuple(str(n) for n in FDI_NUMBERS)

TASK_NUM_CLASSES = {
    "quadrant": 4,
    "tooth": 32,
    "disease": 4,
}

TASK_CLASS_NAMES = {
    "quadrant": quadrant_names,
    "tooth": list(TOOTH_CLASS_NAMES),
    "disease": list(disease_class_names),
}

_FDI_TO_ID: Dict[int, int] = {fdi: i for i, fdi in enumerate(FDI_NUMBERS)}


def quadrant_position_to_fdi(quadrant: int, position: int) -> int:
    if quadrant not in quadrants:
        raise ValueError(f"quadrant must be one of {quadrants}, got {quadrant}")
    if position not in positions:
        raise ValueError(f"position must be one of {positions}, got {position}")
    return quadrant * 10 + position


def fdi_to_quadrant_position(fdi: int) -> Tuple[int, int]:
    """``36 -> (3, 6)``."""
    quadrant, position = divmod(int(fdi), 10)
    if quadrant not in quadrants or position not in positions:
        raise ValueError(f"{fdi} is not a valid permanent-tooth FDI number")
    return quadrant, position


def tooth_class_id(quadrant: int, position: int) -> int:
    return (quadrant - 1) * 8 + (position - 1)


def tooth_class_id_from_fdi(fdi: int) -> int:
    try:
        return _FDI_TO_ID[int(fdi)]
    except KeyError as exc:
        raise ValueError(f"{fdi} is not a valid permanent-tooth FDI number") from exc


def fdi_from_tooth_class_id(class_id: int) -> int:
    if not 0 <= class_id < 32:
        raise ValueError(f"tooth class id must be in [0, 32), got {class_id}")
    return FDI_NUMBERS[class_id]


def split_tooth_class_id(class_id: int):
    quadrant, position = divmod(class_id, 8)
    return quadrant + 1, position + 1


def tooth_long_name(fdi: int) -> str:
    quadrant, position = fdi_to_quadrant_position(fdi)
    side = quadrant_names[quadrant - 1].split(" ", 1)[1]
    return f"tooth {fdi} ({side} {position_names[position - 1]})"


def build_category_remap(
    categories,
    expected_names,
) -> Dict[int, int]:
    wanted = {str(name): i for i, name in enumerate(expected_names)}
    remap: Dict[int, int] = {}
    seen: List[str] = []
    for entry in categories:
        name = str(entry["name"])
        if name not in wanted:
            raise ValueError(
                f"unexpected DENTEX category name {name!r}; "
                f"expected one of {sorted(wanted)}"
            )
        remap[int(entry["id"])] = wanted[name]
        seen.append(name)
    missing = sorted(set(wanted) - set(seen))
    if missing:
        raise ValueError(f"DENTEX categories are missing {missing}")
    if len(seen) != len(set(seen)):
        raise ValueError(f"DENTEX categories contain duplicates: {seen}")
    return remap


def quadrant_remap(categories):
    """``{raw_id: quadrant_index}`` with ``quadrant_index`` in ``[0, 4)``."""
    return build_category_remap(categories, [str(q) for q in quadrants])


def position_remap(categories):
    """``{raw_id: position_index}`` with ``position_index`` in ``[0, 8)``."""
    return build_category_remap(categories, [str(p) for p in positions])


def disease_remap(categories):
    """``{raw_id: disease_index}`` with ``disease_index`` in ``[0, 4)``."""
    return build_category_remap(categories, disease_class_names)
