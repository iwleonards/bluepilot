"""The softer lane-change start (BPLaneChangeEase): only the growth of the request toward the new lane is slowed."""
from itertools import pairwise
from types import SimpleNamespace

from openpilot.cereal import log
from openpilot.common.params import Params
from openpilot.common.test import OpenpilotTestCase
from openpilot.bluepilot.selfdrive.controls.lane_change_ease import CATCH_UP, JERK, MIN_SPEED, LaneChangeEase
from openpilot.sunnypilot.selfdrive.controls.controlsd_ext import ControlsExt

S, D = log.LaneChangeState, log.LaneChangeDirection
V = 30.  # m/s
OFF, LEFT, RIGHT = (S.off, D.none), (S.laneChangeStarting, D.left), (S.laneChangeStarting, D.right)


def drive(ease, accel, change, frames, v=V, active=True):
  """accel: the plan's lateral acceleration, m/s^2, + is right. Returns what is steered for, per frame."""
  return [ease.update(accel / v**2, v, *change, active) * v**2 for _ in range(frames)]


class TestLaneChangeEase(OpenpilotTestCase):
  def test_start_builds_at_the_limit_both_ways(self):
    for change, sign in ((RIGHT, 1), (LEFT, -1)):
      ease = LaneChangeEase()
      drive(ease, 0., OFF, 10)
      out = drive(ease, sign * 1., change, 200)
      self.assertAlmostEqual(out[49], sign * JERK * .5, places=5)  # 0.5 s in
      self.assertAlmostEqual(out[-1], sign * 1., places=5)         # and it gets there

  def test_starts_from_the_curve_the_road_already_has(self):
    ease = LaneChangeEase()
    drive(ease, .6, OFF, 10)
    self.assertAlmostEqual(drive(ease, 1.6, RIGHT, 1)[0], .6 + JERK * .01, places=5)

  def test_steering_back_is_never_held(self):
    for change, sign in ((RIGHT, 1), (LEFT, -1)):
      ease = LaneChangeEase()
      drive(ease, sign * 1., change, 60)
      self.assertAlmostEqual(drive(ease, sign * -.8, change, 1)[0], sign * -.8, places=5)

  def test_catches_up_after_the_change_then_follows_exactly(self):
    ease = LaneChangeEase()
    drive(ease, 0., OFF, 10)
    drive(ease, 1., RIGHT, 20)
    out = drive(ease, 1., OFF, 100)
    self.assertLess(out[0], 1.)
    self.assertLessEqual(max(b - a for a, b in pairwise(out)), CATCH_UP * .01 + 1e-6)
    self.assertAlmostEqual(out[-1], 1., places=5)
    self.assertAlmostEqual(drive(ease, 3., OFF, 1)[0], 3., places=5)  # no limit outside a lane change

  def test_passes_through_when_slow_or_not_steering(self):
    self.assertAlmostEqual(drive(LaneChangeEase(), 1., RIGHT, 1, v=MIN_SPEED - 1)[0], 1., places=5)
    self.assertAlmostEqual(drive(LaneChangeEase(), 1., RIGHT, 1, active=False)[0], 1., places=5)

  def test_controlsd_uses_it_only_with_the_setting_on(self):
    params = Params()
    self.addCleanup(params.remove, "BPLaneChangeEase")
    for on in (False, True):
      params.put_bool("BPLaneChangeEase", on, block=True)
      ext = object.__new__(ControlsExt)
      ext.params, ext._param_update_time = params, 0.
      ext.CP = SimpleNamespace(lateralTuning=SimpleNamespace(which=lambda: "pid"))
      ext.blinker_pause_lateral, ext.lane_change_ease = SimpleNamespace(get_params=lambda: None), LaneChangeEase()
      ext.get_params_sp({})
      meta = SimpleNamespace(laneChangeState=S.off, laneChangeDirection=D.none)
      ext.ease_lane_change(0., V, meta, True)
      meta = SimpleNamespace(laneChangeState=S.laneChangeStarting, laneChangeDirection=D.right)
      got = ext.ease_lane_change(1. / V**2, V, meta, True) * V**2
      self.assertAlmostEqual(got, JERK * .01 if on else 1., places=5)
