import jax.numpy as jnp
import jax.random as jr
import xminigrid
from jax import Array
from xminigrid.core.constants import TILES_REGISTRY, Colors, Tiles
from xminigrid.core.goals import MAX_GOAL_ENCODING_LEN, AgentOnTileGoal
from xminigrid.core.grid import sample_coordinates, sample_direction
from xminigrid.core.rules import EmptyRule
from xminigrid.environment import Environment, EnvParams
from xminigrid.types import AgentState, EnvCarry, State
from xminigrid.wrappers import Wrapper

_rule_encoding = EmptyRule().encode()[None, ...]

MAP = """
...##..........#......B...
...#..#####....#.######...
...#.###..#.####....#.....
...#......#.#..####.#...A.
#.#####.###.#...#.#.#.####
..........#...#.#.#.#.....
##.##########.#...#.####.#
...#..##....#...#...#.##..
.......#..#.#...#.###..##.
##.##.##..#####.###...#.#.
..........#...#.#.#.#.....
#..##########.#.#.#.####.#
..##..##....#.###...#.##..
.#.....#..#.....#..##..##.
.#.##.##..#####.##.#....#.
.#.#..#...#.....#..#.##...
.#.#..#...#..#######..#...
...#......#...........#C.D
"""

CHR_TO_TILE = {
    ".": TILES_REGISTRY[Tiles.FLOOR, Colors.BLACK],
    "#": TILES_REGISTRY[Tiles.WALL, Colors.GREY],
    "A": TILES_REGISTRY[Tiles.GOAL, Colors.RED],
    "B": TILES_REGISTRY[Tiles.GOAL, Colors.YELLOW],
    "C": TILES_REGISTRY[Tiles.GOAL, Colors.GREEN],
    "D": TILES_REGISTRY[Tiles.GOAL, Colors.BLUE],
}

GOAL_COLORS = jnp.asarray([Colors.RED, Colors.YELLOW, Colors.GREEN, Colors.BLUE])

base_grid = jnp.asarray(
    [[CHR_TO_TILE[chr] for chr in line] for line in MAP.strip().splitlines()],
)
_height, _width = base_grid.shape[0:2]


class GoalObservationWrapper(Wrapper):
    def observation_shape(self, params):
        base_shape = self._env.observation_shape(params)
        if isinstance(base_shape, dict):
            assert "img" in base_shape
            obs_shape = {
                **base_shape,
                "goal_encoding": (MAX_GOAL_ENCODING_LEN),
            }
        else:
            obs_shape = {
                "img": self._env.observation_shape(params),
                "goal_encoding": params.ruleset.goal.shape,
            }
        return obs_shape

    def __extend_obs(self, timestep):
        goal_encoding = timestep.state.goal_encoding
        if isinstance(timestep.observation, dict):
            assert "img" in timestep.observation
            extended_obs = {
                **timestep.observation,
                "goal_encoding": goal_encoding,
            }
        else:
            extended_obs = {
                "img": timestep.observation,
                "goal_encoding": goal_encoding,
            }

        timestep = timestep.replace(observation=extended_obs)
        return timestep

    def reset(self, params, key):
        timestep = self._env.reset(params, key)
        timestep = self.__extend_obs(timestep)
        return timestep

    def step(self, params, timestep, action):
        timestep = self._env.step(params, timestep, action)
        timestep = self.__extend_obs(timestep)
        return timestep


class Fetch(Environment[EnvParams, EnvCarry]):
    def default_params(self, **kwargs) -> EnvParams:
        params = EnvParams(height=_height, width=_width)
        params = params.replace(**kwargs)
        if params.max_steps is None:
            params = params.replace(max_steps=10 * params.height)
        return params

    def _generate_problem(self, params: EnvParams, key: Array) -> "State[EnvCarry]":
        key, key_agent, key_color = jr.split(key, 3)

        agent_coords = sample_coordinates(key_agent, base_grid, 1)[0]
        agent = AgentState(agent_coords, direction=sample_direction(key))

        color = jr.choice(key_color, GOAL_COLORS)
        goal_encoding = AgentOnTileGoal(TILES_REGISTRY[Tiles.GOAL, color]).encode()

        state = State(
            key=key,
            step_num=jnp.asarray(0),
            grid=base_grid,
            agent=agent,
            goal_encoding=goal_encoding,
            rule_encoding=_rule_encoding,
            carry=EnvCarry(),
        )
        return state


xminigrid.register(
    id="MiniGrid-Maze",
    entry_point="fetch:Fetch",
)
