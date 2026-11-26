# Квадранты

from typing import Dict, List, Tuple


QUADRANTS = (1, 2, 3, 4)

QUADRANT_NAMES = (
    "Q1 upper-right",
    "Q2 upper-left",
    "Q3 lower-left",
    "Q4 lower-right",
)


# Позиции

POSITIONS = (1, 2, 3, 4, 5, 6, 7, 8)

POSITION_NAMES = (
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

DISEASE_CLASS_NAMES = (
    "Impacted",
    "Caries",
    "Periapical Lesion",
    "Deep Caries",
)

# Зубы: номер FDI = квадрант * 10 + позиция

NUM_QUADRANTS = len(QUADRANTS)
NUM_POSITIONS = len(POSITIONS)
NUM_TEETH = NUM_QUADRANTS * NUM_POSITIONS
NUM_DISEASES = len(DISEASE_CLASS_NAMES)

FDI_NUMBERS = tuple(q * 10 + p for q in QUADRANTS for p in POSITIONS)
TOOTH_CLASS_NAMES = tuple(str(n) for n in FDI_NUMBERS)

TASK_NUM_CLASSES = {
    "quadrant": NUM_QUADRANTS,
    "tooth": NUM_TEETH,
    "disease": NUM_DISEASES,
}

TASK_CLASS_NAMES = {
    "quadrant": list(QUADRANT_NAMES),
    "tooth": list(TOOTH_CLASS_NAMES),
    "disease": list(DISEASE_CLASS_NAMES),
}

_FDI_TO_ID: Dict[int, int] = {fdi: i for i, fdi in enumerate(FDI_NUMBERS)}


def quadrant_position_to_fdi(quadrant: int, position: int) -> int:
    if quadrant not in QUADRANTS:
        raise ValueError(f"quadrant must be one of {QUADRANTS}, got {quadrant}")
    if position not in POSITIONS:
        raise ValueError(f"position must be one of {POSITIONS}, got {position}")
    return quadrant * 10 + position


def fdi_to_quadrant_position(fdi: int) -> Tuple[int, int]:
    """``36 -> (3, 6)``."""
    quadrant, position = divmod(int(fdi), 10)
    if quadrant not in QUADRANTS or position not in POSITIONS:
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
    side = QUADRANT_NAMES[quadrant - 1].split(" ", 1)[1]
    return f"tooth {fdi} ({side} {POSITION_NAMES[position - 1]})"


# Порядок зубов вдоль челюсти, слева направо на снимке (нужен inference/ordering.py)

ARCH_UPPER = tuple(
    [tooth_class_id(1, p) for p in reversed(POSITIONS)]
    + [tooth_class_id(2, p) for p in POSITIONS]
)
ARCH_LOWER = tuple(
    [tooth_class_id(4, p) for p in reversed(POSITIONS)]
    + [tooth_class_id(3, p) for p in POSITIONS]
)
ARCHES = (ARCH_UPPER, ARCH_LOWER)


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
    return build_category_remap(categories, [str(q) for q in QUADRANTS])


def position_remap(categories):
    """``{raw_id: position_index}`` with ``position_index`` in ``[0, 8)``."""
    return build_category_remap(categories, [str(p) for p in POSITIONS])


def disease_remap(categories):
    """``{raw_id: disease_index}`` with ``disease_index`` in ``[0, 4)``."""
    return build_category_remap(categories, DISEASE_CLASS_NAMES)
