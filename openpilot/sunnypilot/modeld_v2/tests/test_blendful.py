"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
import numpy as np

from openpilot.common.realtime import DT_MDL
from openpilot.common.test import OpenpilotTestCase
from openpilot.sunnypilot.modeld_v2.blendful import Blendful
from openpilot.sunnypilot.modeld_v2.constants import ModelConstants

X = np.array(ModelConstants.X_IDXS)
BUILD, RELEASE = 0.5, 2.0


def frame(center=0.0, plan=0.0, k=0.0, probs=(0.9, 0.9), stds=(0.1, 0.1), width=3.5, heading=0.0, edges=None):
  road = heading * X + k * X ** 2 / 2  # BluePilot: heading, the direction the camera moves off the car's nose (rad)
  lines = np.zeros((1, 4, 33, 2))
  lane_stds = np.ones((1, 4, 33, 2))
  for i, off in enumerate((-1.5 * width, -width / 2, width / 2, 1.5 * width)):
    lines[0, i, :, 0] = road + center + off
  lane_stds[0, 1, :, 0], lane_stds[0, 2, :, 0] = stds
  lane_probs = np.zeros((1, 8))
  lane_probs[0, 3], lane_probs[0, 5] = probs
  path = np.zeros((1, 33, 15))
  path[0, :, 0] = X
  path[0, :, 1] = road + plan * np.clip(X / 10, 0, 1)
  path[0, 0, 3:5] = 20.0, 20.0 * heading
  # BluePilot: edges, clear road edges this far left and right of the camera (m); the model always reports some
  road_edges = np.zeros((1, 2, 33, 2))
  road_edges[0, :, :, 0] = road + np.reshape(edges or (-6.0, 6.0), (2, 1))
  edge_stds = np.full((1, 2, 33, 2), 0.2)
  return {'road_edges': road_edges, 'road_edges_stds': edge_stds,
          'lane_lines': lines, 'lane_lines_stds': lane_stds, 'lane_lines_prob': lane_probs, 'plan': path}


def drive(bf, seconds, v=20.0, k=0.0, **kw):
  out = [bf.update(frame(k=k, **kw), v, True, k) for _ in range(int(seconds / DT_MDL))]
  return np.array(out) * v ** 2  # m/s^2


class TestBlendful(OpenpilotTestCase):
  def setup_method(self):
    self.bf = Blendful()

  def test_centered_adds_nothing(self):
    push = drive(self.bf, 5.0)
    assert self.bf.trust > 0.9
    assert np.abs(push).max() < 1e-3

  def test_pulls_toward_lane_center(self):
    push = drive(self.bf, 5.0, center=0.5)
    assert push[-1] > 0.02  # + y side, where the lane center is
    assert self.bf.trust > 0.9
    assert np.all(np.diff(push) <= BUILD * DT_MDL + 1e-9)

  def test_flipping_sides_builds_slowly(self):
    k = 0.002  # 0.8 m/s^2 at 20 m/s
    drive(self.bf, 5.0, k=k, center=0.5)
    push = drive(self.bf, 5.0, k=k, center=-0.5)
    rate = np.diff(push) / DT_MDL
    assert push[-1] < 0
    assert np.all(rate >= -RELEASE - 1e-6)
    assert np.all(rate[push[:-1] <= 0] >= -BUILD - 1e-6)  # once past zero it builds
    crossing = push[1:][(push[:-1] > 0) & (push[1:] <= 0)]
    assert len(crossing) and np.all(crossing >= -BUILD * DT_MDL - 1e-9)

  def test_weak_lines_drive_laneless(self):
    clear = drive(Blendful(), 5.0, center=0.5)[-1]
    faint = Blendful()
    push = drive(faint, 5.0, center=0.5, probs=(0.1, 0.1))
    assert faint.trust < 0.25 and abs(push[-1]) < 0.25 * clear  # faint lines = trust and push scale down
    blurry = Blendful()
    push = drive(blurry, 5.0, center=0.5, stds=(0.8, 0.8))
    assert blurry.trust == 0.0 and np.abs(push).max() < 1e-6  # lines too uncertain = laneless

  def test_lone_line_holds_through_a_blink_in_a_curve(self):
    k, v = 1 / 20, 6.0
    drive(self.bf, 6.0, v=v, k=k, plan=0.4, probs=(0.9, 0.05))
    before = self.bf.trust
    drive(self.bf, 0.25, v=v, k=k, plan=0.4, probs=(0.1, 0.05), stds=(1.0, 0.1))
    bottom = self.bf.trust
    drive(self.bf, 2.0, v=v, k=k, plan=0.4, probs=(0.9, 0.05))
    assert before > 0.5
    assert bottom > 0.5 * before  # keeps latched through flicker
    assert self.bf.trust > 0.85 * before

  def test_yields_when_the_model_goes_around(self):
    drive(self.bf, 6.0)
    push = drive(self.bf, 3.0, plan=0.8)
    assert self.bf.going_around
    assert self.bf.trust < 0.05
    assert abs(push[-1]) < 0.01

  def test_fit_does_not_grow_while_trust_falls(self):
    drive(self.bf, 5.0, center=0.3)
    for i in range(40):
      dk, trust = self.bf.dk, self.bf.trust
      p = 0.9 - 0.02 * i
      self.bf.update(frame(center=0.3, plan=-0.02 * i, probs=(p, p)), 20.0, True, 0.0)
      if self.bf.trust < trust:
        assert abs(self.bf.dk) <= abs(dk) + 1e-12

  def test_toggle_off_returns_zero_and_resets(self):
    drive(self.bf, 5.0, center=0.5)
    assert self.bf.curvature != 0.0
    assert self.bf.update(frame(center=0.5), 20.0, True, 0.0, enabled=False) == 0.0
    assert self.bf.curvature == 0.0 and self.bf.trust == 0.0

  def test_fades_below_min_speed(self):
    drive(self.bf, 5.0, v=10.0, center=0.5)
    start = self.bf.curvature
    out = np.array([self.bf.update(frame(center=0.5), 4.0, True, 0.0) for _ in range(100)])
    assert self.bf.trust == 0.0
    assert abs(out[0]) < abs(start)
    assert abs(out[-1]) < 1e-6

  # BluePilot: where Blendful aims in curves and on one line
  def test_following_the_lane_in_a_curve_adds_nothing(self):
    # F-150 right curve at 36 mph: the camera sits ahead of the rear axle, so it moves toward the inside of the curve
    k, v = 0.0045, 16.0
    push = drive(self.bf, 5.0, v=v, k=k, heading=1.6 * k)
    assert self.bf.trust > 0.9
    assert np.abs(push).max() < 0.01, push[-1]

  def test_one_clear_line_uses_the_width_the_model_reads(self):
    # one line clear since steering began: a guessed width would aim off center, away from that line
    for probs in ((0.05, 0.9), (0.9, 0.05)):
      push = drive(Blendful(), 5.0, probs=probs, width=2.9)
      assert np.abs(push).max() < 0.01, (probs, push[-1])

  def test_a_faint_line_does_not_widen_the_lane(self):
    # F-150 freeway at 79 mph: the dashed right line fades and the model reads it 0.7 m too far right. The left line says
    # the car is centered, so nothing may pull it right. Same after a stop, where the filter starts over
    for stop in (0.0, 3.0):
      bf = Blendful()
      drive(bf, 5.0, v=35.0, width=2.9)
      drive(bf, stop, v=2.0, width=2.9)
      push = drive(bf, 40.0, v=35.0, width=3.6, center=0.35, probs=(0.95, 0.4), stds=(0.1, 0.3))
      assert np.abs(push[-200:]).max() < 0.02, (stop, push[-1])

  def test_never_pulls_toward_a_curb_that_is_close(self):
    # F-150 right curve at 32 mph, a line on the left, a bare curb on the right 0.3 m from the body
    kw = {'v': 14.3, 'k': 0.003, 'probs': (0.95, 0.05), 'width': 2.9}
    assert drive(Blendful(), 5.0, center=0.15, **kw)[-1] > 0.05  # what it does without a curb there
    assert drive(Blendful(), 5.0, center=0.15, edges=(-6.0, 1.33), **kw).max() < 0.01
    assert drive(Blendful(), 5.0, center=0.15, edges=(-6.0, 2.0), **kw)[-1] > 0.05  # plenty of room
    assert drive(Blendful(), 5.0, center=-0.15, edges=(-6.0, 1.33), **kw)[-1] < -0.05  # may still pull away from it
    kw.update(k=-0.003, probs=(0.05, 0.95))
    assert drive(Blendful(), 5.0, center=-0.15, edges=(-1.33, 6.0), **kw).min() > -0.01  # same on the left

  def test_a_curb_does_not_leave_the_car_on_the_painted_line(self):
    # narrow lane, body 0.15 m from the line and 0.5 m from the curb: it still comes back off the line
    for center, edges, probs in ((0.265, (-6.0, 1.515), (0.95, 0.05)), (-0.265, (-1.515, 6.0), (0.05, 0.95))):
      kw = {'center': center, 'probs': probs, 'width': 2.86}
      free = drive(Blendful(), 5.0, **kw)[-1]
      assert abs(free) > 0.02
      assert drive(Blendful(), 5.0, edges=edges, **kw)[-1] / free > 0.9

  def test_a_painted_line_by_a_curb_still_counts_as_the_lane(self):
    push = drive(self.bf, 5.0, center=0.15, width=2.9, edges=(-6.0, 1.33))
    assert push[-1] > 0.02

  def test_lane_line_jitter_is_smoothed_in_curves(self):
    # sunnypilot#2223: the lines' frame-to-frame noise went straight to the wheel above 0.53 m/s^2
    bf = Blendful()
    k = 0.6 / 20.0 ** 2
    drive(bf, 5.0, k=k, center=0.3)
    raw, target = [], []
    bf_target = bf._target
    bf._target = lambda *a: raw.append(bf_target(*a)) or raw[-1]
    for i in range(100):
      drive(bf, DT_MDL, k=k, center=0.3 + 0.05 * (-1) ** i)
      target.append(bf.smooth)
    assert np.std(np.diff(raw)) > 0
    assert np.std(np.diff(target)) < 0.6 * np.std(np.diff(raw))

  def test_keeps_off_the_left_line_in_left_curves(self):
    # F-150 left curves at 35 and 76 mph: the model cuts the inside, 0.35 m from the line with 1 m free on the right
    def push(v, k, **kw):
      return drive(Blendful(), 5.0, v=v, k=k, heading=1.6 * k, **kw)
    for v, k, most in ((16.0, 0.0045, 0.28), (34.0, 0.0007, 0.15)):
      left = push(v, -k)
      assert 0.02 < left[-1] < most, (v, left[-1])
      assert np.all(np.diff(left) <= BUILD * DT_MDL + 1e-9)
      assert np.abs(push(v, k)).max() < 0.01  # right curves: centered already, and the curb is there
      assert np.abs(push(v, 0.0)).max() < 0.01
      assert push(v, -k, probs=(0.05, 0.9)).max() < 0.01  # no line on the left to keep off

  def test_left_curve_aim_is_larger_in_town(self):
    # F-150 at 35 mph: an aim of 0.25 m still left the body 0.45 m from the yellow line, with 0.7 m free on the right
    def push(v, k, right_of_center):
      return drive(Blendful(), 5.0, v=v, k=-k, heading=-1.6 * k, center=-right_of_center)[-1]
    assert push(16.0, 0.0045, 0.25) > 0.02
    assert abs(push(16.0, 0.0045, 0.35)) < 0.01
    assert abs(push(34.0, 0.0007, 0.15)) < 0.01  # freeway unchanged
    assert push(34.0, 0.0007, 0.25) < -0.02

  def test_move_over_replaces_the_left_curve_aim(self):
    # passing a truck in a left curve: the shift away from it is the same as in the mirrored right curve, where there is
    # no aim. Not cut short with the truck on the right, not doubled with it on the left
    v, k = 34.0, 0.0007
    def push(k, nudge):
      bf = Blendful()
      for _ in range(int(5.0 / DT_MDL)):
        out = bf.update(frame(k=k, heading=1.6 * k), v, True, k, nudge=nudge)
      return out * v ** 2
    for nudge in (0.25, -0.25):
      assert abs(push(-k, nudge)) > 0.05
      assert abs(push(-k, nudge) + push(k, -nudge)) < 0.01, nudge
    assert push(-k, 0.05) < push(-k, 0.0)  # fades, no step
  # End BluePilot
