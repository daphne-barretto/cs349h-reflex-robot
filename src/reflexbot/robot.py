"""A differential-drive robot (two wheels) moving in the plane.

State: (x, y, theta) = position in metres and heading in radians.
Inputs: two motor commands in [-1, 1], one per wheel.
Sensors: forward-angled proximity sensors (think cheap IR rangers or
whiskers) whose reading rises smoothly from 0 (nothing nearby) to 1 (touching).

The smooth sensor model is deliberate: an abrupt contact sensor would make
the closed-loop dynamics discontinuous and the gradients unreliable.
"""

from dataclasses import dataclass

import jax
import jax.numpy as jnp

from .arena import Arena


@dataclass(frozen=True)
class RobotParams:
    radius: float = 0.08          # body radius (m)
    wheel_base: float = 0.16      # distance between the wheels (m)
    base_speed: float = 0.2       # wheel speed when the motor command is 0 (m/s)
    motor_gain: float = 0.3       # wheel speed added per unit motor command (m/s)
    sensor_angles: tuple = (0.5, -0.5)  # sensor directions relative to heading (rad): left, right
    sensor_range: float = 0.1     # decay length of the proximity signal (m)


def sensor_readings(state, arena: Arena, p: RobotParams):
    """Proximity readings in (0, 1], one per sensor."""
    x, y, theta = state[0], state[1], state[2]
    angles = theta + jnp.asarray(p.sensor_angles)
    dist = jax.vmap(lambda a: arena.ray_distance(x, y, a))(angles)
    gap = jnp.clip(dist - p.radius, 0.0)  # free space between body and wall
    return jnp.exp(-gap / p.sensor_range)


def wheel_speeds(motor_cmd, p: RobotParams):
    """Left and right wheel speeds (m/s) from motor commands in [-1, 1]."""
    return p.base_speed + p.motor_gain * motor_cmd


def body_velocity(motor_cmd, p: RobotParams):
    """Forward speed v (m/s) and turn rate omega (rad/s)."""
    vl, vr = wheel_speeds(motor_cmd, p)
    return (vl + vr) / 2.0, (vr - vl) / p.wheel_base


def kinematics(state, motor_cmd, p: RobotParams):
    """d(x, y, theta)/dt for a differential-drive (unicycle) robot."""
    v, omega = body_velocity(motor_cmd, p)
    theta = state[2]
    return jnp.stack([v * jnp.cos(theta), v * jnp.sin(theta), omega])
