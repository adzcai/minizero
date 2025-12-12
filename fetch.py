import jax.numpy as jnp
import jax.random as jr
import xminigrid
from flax import struct
from jax import Array
from xminigrid import environment
from xminigrid.core.constants import TILES_REGISTRY, Colors, Tiles
from xminigrid.core.goals import MAX_GOAL_ENCODING_LEN, AgentOnTileGoal
from xminigrid.core.grid import sample_coordinates, sample_direction
from xminigrid.core.rules import EmptyRule
from xminigrid.types import AgentState, EnvCarry, State
from xminigrid.wrappers import Wrapper

_rule_encoding = EmptyRule().encode()[None, ...]


SMALL_MAP = """
A B#   
   # # 
   # # 
##   #C
     ##
 #####D
 #   # 
   #   
"""

BIG_MAP = """
   ##          #      B   
   #  #####    # ######   
   # ###  # ####    #     
   #      # #  #### #   A 
# ##### ### #   # # # ####
          #   # # # #     
## ########## #   # #### #
   #  ##    #   #   # ##  
       #  # #   # ###  ## 
## ## ##  ##### ###   # # 
          #   # # # #     
#  ########## # # # #### #
  ##  ##    # ###   # ##  
 #     #  #     #  ##  ## 
 # ## ##  ##### ## #    # 
 # #  #   #     #  # ##   
 # #  #   #  #######  #   
   #      #           #C D
"""


CHR_TO_TILE = {
    " ": TILES_REGISTRY[Tiles.FLOOR, Colors.BLACK],
    "#": TILES_REGISTRY[Tiles.WALL, Colors.GREY],
    "A": TILES_REGISTRY[Tiles.GOAL, Colors.RED],
    "B": TILES_REGISTRY[Tiles.GOAL, Colors.YELLOW],
    "C": TILES_REGISTRY[Tiles.GOAL, Colors.GREEN],
    "D": TILES_REGISTRY[Tiles.GOAL, Colors.BLUE],
}

MAPS = {
    key: jnp.asarray(
        [[CHR_TO_TILE[chr] for chr in line] for line in value.splitlines()[1:]],
    )
    for key, value in {
        "7x7": SMALL_MAP,
        "18x23": BIG_MAP,
    }.items()
}

GOAL_COLORS = jnp.asarray([Colors.RED, Colors.YELLOW, Colors.GREEN, Colors.BLUE])


class EnvParams(environment.EnvParams):
    map_name: str = struct.field(pytree_node=False, default="7x7")
    goal_sampling: str = struct.field(pytree_node=False, default="random")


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


class Fetch(environment.Environment[EnvParams, EnvCarry]):
    def default_params(self, **kwargs) -> EnvParams:
        params = EnvParams(**kwargs)
        if params.max_steps is None:
            params = params.replace(max_steps=10 * params.height)
        return params

    def test_params(self, params: EnvParams):
        if params.goal_sampling == "rotation_opposite":
            return params.replace(goal_sampling="opposite")
        return params

    def _generate_problem(self, params: EnvParams, key: Array) -> "State[EnvCarry]":
        key, key_flip, key_agent = jr.split(key, 3)

        grid = MAPS[params.map_name]

        # flip
        flip_lr, flip_ud = jr.bernoulli(key_flip, shape=(2,))
        grid = jnp.where(flip_lr, jnp.fliplr(grid), grid)
        grid = jnp.where(flip_ud, jnp.flipud(grid), grid)

        if params.goal_sampling == "random":
            key, key_goal = jr.split(key)
            color = jr.choice(key_goal, GOAL_COLORS)
        elif params.goal_sampling in {"rotation", "rotation_opposite"}:
            color = GOAL_COLORS[2 * flip_lr + flip_ud]
        elif params.goal_sampling == "opposite":
            color = GOAL_COLORS[2 * (1 - flip_lr) + (1 - flip_ud)]
        else:
            msg = "Invalid goal sampling method " + params.goal_sampling
            raise ValueError(msg)

        agent_coords = sample_coordinates(key_agent, grid, 1)[0]
        agent = AgentState(agent_coords, direction=sample_direction(key))

        state = State(
            key=key,
            step_num=jnp.asarray(0),
            grid=grid,
            agent=agent,
            goal_encoding=encode_goal(color),
            rule_encoding=_rule_encoding,
            carry=EnvCarry(),
        )
        return state


def encode_goal(color):
    return AgentOnTileGoal(TILES_REGISTRY[Tiles.GOAL, color]).encode()


xminigrid.register(
    id="MiniGrid-Maze-7x7",
    entry_point="fetch:Fetch",
    map_name="7x7",
    goal_sampling="random",
)


xminigrid.register(
    id="MiniGrid-Maze-7x7-rotation",
    entry_point="fetch:Fetch",
    map_name="7x7",
    goal_sampling="rotation",
)

xminigrid.register(
    id="MiniGrid-Maze-7x7-rotation-opposite",
    entry_point="fetch:Fetch",
    map_name="7x7",
    goal_sampling="rotation_opposite",
)
