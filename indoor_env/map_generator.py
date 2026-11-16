"""Random indoor map generator.

Use generate_indoor_map() to generate the map.

The map is a 2D array (grid[y, x]):
    0 = FREE  (room or corridor)
    1 = WALL  (wall or any other non-free space)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

UNKNOWN = -1
FREE = 0
WALL = 1

# "doors":     every room fills its leaf -> rooms connect directly through doors
# "corridors": every room is shrunk      -> rooms connect only through corridors
# "mixed":     each room is full with probability full_room_prob
CONNECTION_MODES = ("mixed", "doors", "corridors")


@dataclass()
class Room:
    """Free rectangle with inclusive bounds. x = column, y = row."""

    x0: int
    y0: int
    x1: int
    y1: int

    def random_cell(self, rng: np.random.Generator) -> tuple[int, int]:
        return int(rng.integers(self.x0, self.x1 + 1)), int(
            rng.integers(self.y0, self.y1 + 1)
        )

    def transposed(self) -> Room:
        return Room(self.y0, self.x0, self.y1, self.x1)


@dataclass()
class BSPRegion:
    """A BSP region bounded by wall lines, inclusive. Either has children or a room."""

    x0: int
    y0: int
    x1: int
    y1: int
    axis: str | None = (
        None  # "x": vertical wall at column `split`; "y": horizontal wall at row `split`
    )
    split_coord: int = -1  # the coordinate where the region is divided
    children: tuple[BSPRegion, BSPRegion] | None = None
    room: Room | None = None

    def rooms(self) -> list[Room]:
        """Returns all the rooms, including the childrens'"""
        if self.children is None:
            return [self.room]
        return self.children[0].rooms() + self.children[1].rooms()

    def _split(
        self, min_leaf_size: int, max_leaf_size: int, rng: np.random.Generator
    ) -> (
        None
    ):  # rng is passed as an argument to allow for reproduction of the same map for debugging
        """Recursively split a region into smaller regions. min_leaf_size = minimum leaf width and height, max_leaf_size = max size"""
        min_span = (
            min_leaf_size + 1
        )  # distance between two wall lines that leaves min_leaf_size free cells

        width = self.x1 - self.x0
        height = self.y1 - self.y0

        can_x = width >= 2 * min_span  # can we split using a vertical wall
        can_y = height >= 2 * min_span  # can we split using a horizontal wall
        small_enough = width - 1 <= max_leaf_size and height - 1 <= max_leaf_size

        if not (can_x or can_y) or (small_enough and rng.random() < 0.3):
            return  # not splitting anymore (leaf)

        # splitting region by thickness or randomly if height~=width
        if can_x and can_y:
            if width > 1.25 * height:
                axis = "x"
            elif height > 1.25 * width:
                axis = "y"
            else:
                axis = "x" if rng.random() < 0.5 else "y"
        else:
            axis = "x" if can_x else "y"

        if axis == "x":
            s = int(rng.integers(self.x0 + min_span, self.x1 - min_span + 1))
            children = (
                BSPRegion(self.x0, self.y0, s, self.y1),
                BSPRegion(s, self.y0, self.x1, self.y1),
            )
        else:
            s = int(rng.integers(self.y0 + min_span, self.y1 - min_span + 1))
            children = (
                BSPRegion(self.x0, self.y0, self.x1, s),
                BSPRegion(self.x0, s, self.x1, self.y1),
            )

        self.axis, self.split_coord, self.children = axis, s, children
        for child in children:
            child._split(min_leaf_size, max_leaf_size, rng)

    def _room_coord(
        self,
        min_coord: int,
        max_coord: int,
        min_room_size: int,
        max_room_size: int,
        rng: np.random.Generator,
    ) -> tuple[int, int]:
        """Randomly chooses the room coordinates for either x or y axis. Returns the beginning and end coordinates."""
        n = max_coord - min_coord + 1
        size = int(rng.integers(max(min_room_size, n // 2), min(n - 1, max_room_size)))
        start = int(rng.integers(min_coord + 1, max_coord - size + 1))
        return start, start + size - 1

    def _place_rooms(
        self,
        grid: np.ndarray,
        rng: np.random.Generator,
        p_full: float,
        min_room_size: int,
        max_room_size: int,
    ) -> None:
        """Place the rooms on the grid."""
        if self.children is not None:
            for child in self.children:
                child._place_rooms(grid, rng, p_full, min_room_size, max_room_size)
            return

        ix0, iy0, ix1, iy1 = (
            self.x0 + 1,
            self.y0 + 1,
            self.x1 - 1,
            self.y1 - 1,
        )  # interior of the leaf
        if rng.random() < p_full:
            room = Room(ix0, iy0, ix1, iy1)
        else:
            x0, x1 = self._room_coord(ix0, ix1, min_room_size, max_room_size, rng)
            y0, y1 = self._room_coord(iy0, iy1, min_room_size, max_room_size, rng)
            room = Room(x0, y0, x1, y1)

        self.room = room
        grid[room.y0 : room.y1 + 1, room.x0 : room.x1 + 1] = FREE

    def _connect(
        self,
        grid: np.ndarray,
        rng: np.random.Generator,
        door_width: int,
        corridor_width: int,
        loop_prob,
    ) -> None:
        """Connect the rooms with either doors or cooridors."""
        if self.children is None:
            return
        for child in self.children:
            child._connect(grid, rng, door_width, corridor_width, loop_prob)

        left, right = self.children[0].rooms(), self.children[1].rooms()

        # Work as if the split wall is always vertical: for a horizontal wall, use the
        # transposed grid (view) and transposed rooms.
        view = grid
        if self.axis == "y":
            view = grid.T
            left = [r.transposed() for r in left]
            right = [r.transposed() for r in right]

        pairs = _rank_pairs(left, right, rng)
        n_links = 2 if (len(pairs) > 1 and rng.random() < loop_prob) else 1
        for a, b in pairs[:n_links]:
            _link(view, a, b, self.split_coord, rng, door_width, corridor_width)


def generate_indoor_map(
    size: tuple[int, int] = (100, 100),
    connection: str = "mixed",
    rng: np.random.Generator | None = None,
    min_leaf_size: int = 8,
    max_leaf_size: int = 24,
    min_room_size: int = 3,
    full_room_prob: float = 0.5,
    door_width: tuple[int, int] = (2, 4),
    corridor_width: tuple[int, int] = (1, 3),
    loop_prob: float = 0.15,
) -> np.ndarray:
    """Generate a random, fully connected indoor map.

    Args:
        size: (height, width) of the map in cells.
        connection: one of ["mixed", "doors", "corridors"] (see CONNECTION_MODES).
        rng: a np.random.Generator or None for a random seed.
        min_leaf_size: smallest side length of a leaf's interior, in cells (>= 5).
        max_leaf_size: leaves with both sides at most this size may stop splitting.
            Must be at least 2 * min_room_size.
        min_room_size: smallest side length of a room's interior, in cells.
        full_room_prob: in "mixed" mode, chance that a room fills its whole leaf.
        door_width: (min, max) door width in cells.
        corridor_width: (min, max) corridor width in cells.
        loop_prob: chance of adding a second link at a split, which creates loops.

    Returns:
        np.int8 array of the given shape, 0 = free, 1 = wall. The outer border is always wall.
    """
    if connection not in CONNECTION_MODES:
        raise ValueError(
            f"connection must be one of {CONNECTION_MODES}, got {connection!r}"
        )
    if min_leaf_size < 5:
        raise ValueError("min_leaf_size must be >= 5")
    if max_leaf_size < 2 * min_room_size:
        raise ValueError("max_leaf_size must be >= 2 * min_leaf_size")
    if min_room_size < door_width[0] or min_room_size < corridor_width[0]:
        raise ValueError(
            "min_room_size must be >= min door_width and min corridor_width"
        )
    height, width = size
    if min(height, width) < min_leaf_size + 2:
        raise ValueError(f"shape {size} is too small for min_leaf_size={min_leaf_size}")

    rng = np.random.default_rng(rng)
    p_full = {"doors": 1.0, "corridors": 0.0, "mixed": full_room_prob}[
        connection
    ]  # the probability that the room will be full. If we want only doors, then p_full=1, if only corridors, then p_full=0

    grid = np.full(size, WALL, dtype=np.int8)
    root = BSPRegion(0, 0, width - 1, height - 1)
    root._split(min_leaf_size, max_leaf_size, rng)
    root._place_rooms(grid, rng, p_full, min_room_size, max_leaf_size)
    root._connect(grid, rng, door_width, corridor_width, loop_prob)
    return grid


def is_connected(grid: np.ndarray) -> bool:
    """Checks if all the rooms are connected."""
    _, n_regions = ndimage.label(
        grid == FREE
    )  # returns the total number of connected regions
    return n_regions == 1


def _rank_pairs(
    left_rooms: list[Room], right_rooms: list[Room], rng: np.random.Generator
) -> list[tuple[Room, Room]]:
    """Orders pairs of rooms on opposite sides of a dividing wall based on whether they face each other and the distance between them."""
    scored = []
    for left_room in left_rooms:
        for right_room in right_rooms:
            overlap = (
                min(left_room.y1, right_room.y1) - max(left_room.y0, right_room.y0) + 1
            )  # the amount of rows the left and right room have in common
            gap = (
                right_room.x0 - left_room.x1 - 1
            )  # the amount of cells between the rooms
            scored.append(((overlap < 1, gap, rng.random()), left_room, right_room))
    scored.sort(key=lambda t: t[0])
    return [(a, b) for _, a, b in scored]


def _link(
    view: np.ndarray,
    left_room: Room,
    right_room: Room,
    split_coord: int,
    rng: np.random.Generator,
    door_width: int,
    corridor_width: int,
) -> None:
    """Connect room a (left of wall column s) to room b (right of it)."""
    lo, hi = max(left_room.y0, right_room.y0), min(left_room.y1, right_room.y1)
    overlap = hi - lo + 1

    # Both rooms touch the wall and face each other: cut a door.
    if (
        overlap >= 1
        and left_room.x1 == split_coord - 1
        and right_room.x0 == split_coord + 1
    ):
        dw = min(int(rng.integers(door_width[0], door_width[1] + 1)), overlap)
        y = int(rng.integers(lo, hi - dw + 2))
        view[y : y + dw, split_coord] = FREE
        return

    cw = int(rng.integers(corridor_width[0], corridor_width[1] + 1))

    # Rooms face each other across a gap: straight corridor.
    if overlap >= 1:
        cw = min(cw, overlap)
        y = int(rng.integers(lo, hi - cw + 2))
        view[y : y + cw, left_room.x1 + 1 : right_room.x0] = FREE
        return

    # Rooms are offset: L-shaped corridor, horizontal leg then vertical leg.
    ax, ay = left_room.random_cell(rng)
    bx, by = right_room.random_cell(rng)
    _carve_rect(view, min(ax, bx), ay, max(ax, bx), ay + cw - 1)
    _carve_rect(view, bx, min(ay, by), bx + cw - 1, max(ay, by))


def _carve_rect(view: np.ndarray, x0: int, y0: int, x1: int, y1: int) -> None:
    """Set an inclusive rectangle to FREE, never touching the outer border."""
    h, w = view.shape
    x0, y0 = max(x0, 1), max(y0, 1)
    x1, y1 = min(x1, w - 2), min(y1, h - 2)
    if x0 <= x1 and y0 <= y1:
        view[y0 : y1 + 1, x0 : x1 + 1] = FREE
