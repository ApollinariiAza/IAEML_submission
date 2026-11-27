from functools import partial
import jax
import jax.numpy as jnp
import equinox as eqx
from env.base import BaseEnv, BaseEnvState

MAX_SPEED = 3.0
MAX_ACCEL = 2.0
MAX_STEER = 0.65
WHEELBASE = 0.8

def dynamics(pos, heading, speed, action, dt):
    a, steer = jnp.clip(action, -1., 1.) * jnp.array([MAX_ACCEL, MAX_STEER])
    resistance = 0.2 * speed + 0.05 * speed**2
    v = jnp.clip(speed + dt * (a - resistance), 0., MAX_SPEED)
    theta = heading + dt * v * jnp.tan(steer) / WHEELBASE
    theta = jnp.arctan2(jnp.sin(theta), jnp.cos(theta))
    direction = jnp.array([jnp.cos(theta), jnp.sin(theta)])
    return pos + dt * v * direction, theta, v, direction

class RobotaxiState(BaseEnvState):
    speed: jax.Array
    heading: jax.Array

class RobotaxiEnv(BaseEnv):
    @staticmethod
    def init_params(*args, **kwargs):
        params, s = BaseEnv.init_params(*args, **kwargs)
        state = RobotaxiState(**vars(s), speed=jnp.float32(0), heading=jnp.arctan2(s.agent_forward_dir[1], s.agent_forward_dir[0]))
        return params, state

    @staticmethod
    def get_observation(s, env_params):
        base = BaseEnv.get_observation(s, env_params)
        f = s.agent_forward_dir
        left = jnp.array([-f[1], f[0]])
        basis = jnp.stack([f, left], axis=1)
        goal = (s.goal_pos - s.agent_pos) @ basis
        return jnp.concatenate([jnp.ravel(base.distance_to_path / 5), base.direction_of_path @ basis, (base.collision_rays @ basis / env_params.perception_radius).ravel(), jnp.array([s.speed / MAX_SPEED]), goal / 20])

    @staticmethod
    @partial(jax.jit, static_argnames=("env_params",))
    def reset(key, env_params, init_state):
        return RobotaxiEnv.get_observation(init_state, env_params), init_state

    @staticmethod
    @partial(jax.jit, static_argnames=("env_params",))
    def step(key, env_state, action, env_params):
        s = env_state
        pos, heading, speed, direction = dynamics(s.agent_pos, s.heading, s.speed, action, env_params.step_size)
        moving = BaseEnv._move_kinematic_obstacles(s, env_params)
        obstacles = jnp.concatenate([s.static_obstacles, moving])
        time = s.time + 1
        path = jax.lax.cond(time % env_params.fps == 0, lambda: BaseEnv._find_path(pos, s.goal_pos, obstacles, env_params), lambda: s.path_array)
        new = eqx.tree_at(lambda x: (x.agent_pos,x.heading,x.speed,x.agent_forward_dir,x.kinematic_obstacles,x.time,x.path_array), s, (pos,heading,speed,direction,moving,time,path))
        collision = BaseEnv._check_collisions(pos, obstacles)
        bounds = jnp.array(env_params.map_height_width[::-1])
        collision = collision | jnp.any((pos < 0) | (pos >= bounds))
        success = BaseEnv._check_goal(pos,s.goal_pos) & ~collision
        timeout = time >= env_params.max_steps_in_episode
        progress = jnp.linalg.norm(s.goal_pos-s.agent_pos)-jnp.linalg.norm(s.goal_pos-pos)
        reward = 2*progress - 0.002 - 0.001*jnp.square(jnp.clip(action[1],-1,1)) + 20*success - 20*collision
        obs = RobotaxiEnv.get_observation(new,env_params)
        return obs,new,reward,success|collision|timeout,dict(success=success,collision=collision,timeout=timeout,time=time)
