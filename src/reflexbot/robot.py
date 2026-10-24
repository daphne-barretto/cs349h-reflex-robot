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
    sensor_angles: tuple = (0.5, -0.5)  # proximity sensor directions relative to heading (rad): left, right
    sensor_range: float = 0.1     # decay length of the proximity signal (m)
    cliff_sensors: tuple = ()     # downward cliff sensors: body-frame (forward, lateral) floor spots (m); reflex 2
    cliff_len: float = 0.01       # width of a cliff sensor's floor/void transition (smoothstep ramp, m)

    @property
    def n_sensors(self) -> int:
        """Inputs the controller sees: proximity readings followed by cliff readings."""
        return len(self.sensor_angles) + len(self.cliff_sensors)


def body_points(state, points):
    """World positions (n, 2) of body-frame points given as (forward, lateral) offsets (n, 2)."""
    x, y, theta = state[0], state[1], state[2]
    pts = jnp.asarray(points, dtype=float).reshape(-1, 2)
    c, s = jnp.cos(theta), jnp.sin(theta)
    return jnp.stack([x + pts[:, 0] * c - pts[:, 1] * s, y + pts[:, 0] * s + pts[:, 1] * c], axis=-1)


def proximity_readings(state, arena: Arena, p: RobotParams):
    """Proximity readings in (0, 1], one per sensor angle (shape (0,) without proximity sensors)."""
    if len(p.sensor_angles) == 0:
        return jnp.zeros((0,))
    x, y, theta = state[0], state[1], state[2]
    angles = theta + jnp.asarray(p.sensor_angles)
    dist = jax.vmap(lambda a: arena.ray_distance(x, y, a))(angles)
    gap = jnp.clip(dist - p.radius, 0.0)  # free space between body and wall
    return jnp.exp(-gap / p.sensor_range)


def cliff_readings(state, arena: Arena, p: RobotParams):
    """Downward cliff sensor readings in [0, 1], one per spot: 0 over the floor, 1 over the void.

    Smoothstep of the spot's signed distance d inside the floor: 0.5 on the
    edge, exactly 0 for d >= cliff_len / 2, exactly 1 for d <= -cliff_len / 2
    (a floor-facing IR sensor is almost binary; a long tail would let a
    memoryless map detect the edge early and win without memory).
    """
    if len(p.cliff_sensors) == 0:
        return jnp.zeros((0,))
    spots = body_points(state, p.cliff_sensors)
    d = arena.ledge_distance(spots[:, 0], spots[:, 1])
    u = jnp.clip(0.5 - d / p.cliff_len, 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def sensor_readings(state, arena: Arena, p: RobotParams):
    """All controller inputs: proximity readings, then cliff readings (unchanged for robots without cliff sensors)."""
    return jnp.concatenate([proximity_readings(state, arena, p), cliff_readings(state, arena, p)])


def wheel_points(state, p: RobotParams):
    """World positions (2, 2) of the left and right wheel contact points."""
    return body_points(state, [[0.0, p.wheel_base / 2], [0.0, -p.wheel_base / 2]])


def wheel_margin(state, arena: Arena, p: RobotParams):
    """Signed distance of the nearer wheel inside the floor (m); the robot falls when it is negative."""
    w = wheel_points(state, p)
    return jnp.min(arena.ledge_distance(w[:, 0], w[:, 1]))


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
