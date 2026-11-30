"""A car ramp's shape, shared by car_ramps.py (the ramp) and bridge_parts.py (its parapets).

Vanilla's ramps_01 (docs/vehicle_ramps.md): 20 squares a storey, in four 24-slot blocks rising
N, S, W, E; segment k (1-20) from 5 (k - 1) to 5 k hundredths of a storey.
"""
STEPS = 20                     # squares a storey (vanilla's ramp20)
STOREY = 3.0                   # map metres (walls.py: a storey is 192 px)
RISE = STOREY / STEPS          # 0.15 m a square
DIRS = ("N", "S", "W", "E")    # vanilla's order of the 24-slot blocks


def height(d: str, k: int, x: float, y: float) -> float:
    """Segment k's top at map point (x, y) of its square (x east, y south, 0-1), map metres."""
    t = {"N": 1 - y, "S": y, "W": 1 - x, "E": x}[d]
    return RISE * (k - 1 + t)
