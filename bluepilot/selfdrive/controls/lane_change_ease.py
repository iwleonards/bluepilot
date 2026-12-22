"""A softer start to openpilot's lane changes (BPLaneChangeEase).

The driving model asks for a lane change's full sideways push within about half a second. While the change starts, the
request may grow toward the new lane only JERK fast. Steering back, or the other way, is never held, so the result is
always between what was steered for last and what the plan asks for now. modelV2 keeps the plan and controlsState what
was steered for, so a log shows what this did."""
from openpilot.cereal import log
from openpilot.common.realtime import DT_CTRL

JERK = 1.0  # m/s^3: 32 logged F-150 lane changes then ask for 0.45 m/s^2 at 0.5 s (0.83 without; BlueCruise 0.42, #785)
CATCH_UP = 5.0  # m/s^3, back to the plan once the change is no longer starting
MIN_SPEED = 15.0  # m/s

State, Direction = log.LaneChangeState, log.LaneChangeDirection


class LaneChangeEase:
  def __init__(self):
    self.accel = 0.0  # the lateral acceleration steered for last frame, m/s^2, + is right
    self.sign = 0  # the way being eased: 1 right, -1 left, 0 not easing

  def update(self, curvature: float, v_ego: float, state, direction, active: bool) -> float:
    v2 = max(v_ego, 1.0)**2
    want = curvature * v2
    starting = active and v_ego > MIN_SPEED and state == State.laneChangeStarting and direction != Direction.none
    if starting:
      self.sign = 1 if direction == Direction.right else -1
    elif not active:
      self.sign = 0
    if self.sign:
      eased = self.sign * min(self.sign * want, self.sign * self.accel + (JERK if starting else CATCH_UP) * DT_CTRL)
      if eased == want and not starting:
        self.sign = 0
      want = eased
    self.accel = want
    return want / v2
