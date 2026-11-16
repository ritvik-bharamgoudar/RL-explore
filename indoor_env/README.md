# Indoor Map Generation

Random indoor environments made of rooms connected by doors and/or corridors, plus a
[Gymnasium](https://gymnasium.farama.org/) environment that drops an agent into them.

```text
indoor_env/
├── map_generator.py   # generate_indoor_map(): builds a random map as a 2D array
├── env.py             # IndoorEnv: Gymnasium environment built on the generator
└── __init__.py        # public API; registers the env as "IndoorEnv-v0"
```

## Map format

A map is a 2D `np.int8` array indexed `grid[y, x]` (row, column), 100×100 by default:

| Value   | Constant  | Meaning                                         |
| ------: | ----------- | ------------------------------------------------- |
| `-1`    | `UNKNOWN` | not yet seen by the agent (discovered map only) |
| `0`     | `FREE`    | room or corridor                                |
| `1`     | `WALL`    | wall or any other non-free space                |

Generated maps contain only `FREE` and `WALL`. The outer border is always wall, and
every free cell can be reached from every other free cell (4-connected).

## Generating a map

```python
from indoor_env import generate_indoor_map, is_connected

grid = generate_indoor_map((100, 100), connection="mixed", rng=0)
assert is_connected(grid)
```

`rng` accepts a `np.random.Generator`, an int seed, or `None` for a random map.
The same seed always gives the same map.

### Connection modes

| `connection`  | Rooms                                   | How they connect                    |
|---------------|-----------------------------------------|-------------------------------------|
| `"doors"`     | every room fills its region             | doors in shared walls, no corridors |
| `"corridors"` | every room is smaller than its region   | corridors only                      |
| `"mixed"`     | each room is full with `full_room_prob` | doors and corridors                 |

### How it works

The generator uses binary space partitioning (BSP):

1. **Split.** The map is split recursively into rectangular regions separated by
   1-cell-thick wall lines, until regions are between `min_leaf_size` and
   `max_leaf_size`.
2. **Place rooms.** Each final region gets one room. A *full* room fills the whole
   region, so it shares walls with its neighbours. Otherwise the room is a smaller
   rectangle with wall around it.
3. **Connect.** At every split, one room on each side is linked:
   - two full rooms facing each other across the wall → a **door** is cut in the wall
   - rooms facing each other across a gap → a **straight corridor**
   - rooms that don't line up → an **L-shaped corridor**

   Because both sides of every split are linked, the whole map is always connected.
   With probability `loop_prob` a second link is added, which creates loops.

L-shaped corridors can pass through other rooms on the way. The map stays connected,
but it occasionally looks less tidy than a real floor plan.

### Parameters

| Parameter        | Default    | Meaning                                           |
|------------------|------------|---------------------------------------------------|
| `size`           | (100, 100) | (height, width) in cells                          |
| `connection`     | "mixed"    | see connection modes above                        |
| `rng`            | None       | generator, int seed, or None                      |
| `min_leaf_size`  | 8          | smallest side of a region's interior (≥ 5)        |
| `max_leaf_size`  | 24         | regions with both sides ≤ this may stop splitting |
| `min_room_size`  | 3          | smallest side of a shrunk room                    |
| `full_room_prob` | 0.5        | `"mixed"` only: chance a room fills its region    |
| `door_width`     | (2, 4)     | (min, max) door width                             |
| `corridor_width` | (1, 3)     | (min, max) corridor width                         |
| `loop_prob`      | 0.15       | chance of a second link at a split                |

For fewer, larger rooms, raise `min_leaf_size` and `max_leaf_size` together.

## Gymnasium environment

```python
import gymnasium as gym
import indoor_env  # registers "IndoorEnv-v0"

env = gym.make("IndoorEnv-v0", default_connection="mixed", max_steps=1000)
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
```

Every `reset()` generates a new map and places the agent on a random free cell.

### Constructor arguments

| Argument             | Default    | Meaning                                         |
|----------------------|------------|-------------------------------------------------|
| `size`               | (100, 100) | (height, width) of the map                      |
| `default_connection` | "mixed"    | connection mode used when reset doesn't set one |
| `max_steps`          | 1000       | episode is truncated after this many steps      |
| `render_mode`        | None       | `None`, `"rgb_array"` or `"human"`              |
| `map_kwargs`         | None       | extra arguments for `generate_indoor_map()`     |

### Reset options

Pass these as `env.reset(options={...})`:

| Option           | Meaning                                                                               |
|------------------|---------------------------------------------------------------------------------------|
| `"connection"`   | connection mode for this episode only                                                 |
| `"grid"`         | use this map instead of generating one (e.g. for evaluation)                          |
| `"agent_coords"` | start the agent at `(x, y)`; raises `ValueError` if off the map or not on a free cell |

### Actions

`Discrete(8)`: one-cell moves, defined in `MOVES` in `env.py`. `ACTIONS[i]` gives the
direction name for action `i`. `y` grows downward, so `"N"` is `(0, -1)`.

| Action | 0 | 1  | 2 | 3  | 4 | 5  | 6 | 7  |
|--------|---|----|---|----|---|----|---|----|
| Name   | N | NE | E | SE | S | SW | W | NW |

A move into a wall or off the map leaves the agent where it is; `info["moved"]` says
whether the agent moved.

### Observation

A dict:

- `"grid"`: the **discovered map**, the same shape as the map. Cells the agent has
  visited hold their true value; all others are `UNKNOWN` (`-1`).
- `"agent"`: the agent's position as `(x, y)`.

### Reward

`_compute_reward()` currently returns `0.0`. This is where the reward design goes.

### Rendering

`render_mode="rgb_array"` returns an RGB image of the full map (free = white,
wall = black, agent = red). `render_mode="human"` shows the same image in a
matplotlib window that updates each step.
