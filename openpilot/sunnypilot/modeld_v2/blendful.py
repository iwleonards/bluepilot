"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
import numpy as np

from openpilot.common.filter_simple import FirstOrderFilter
from openpilot.common.realtime import DT_MDL
from openpilot.sunnypilot.modeld_v2.constants import ModelConstants, Plan
# BluePilot: the in-lane nudge's cap, and what it takes for the car's body, a clear road edge and the room kept to one
from openpilot.bluepilot.selfdrive.controls.radar.lane_nudge import BODY_WIDTH, EDGE_MAX_STD, NUDGE_MAX, ROOM_MARGIN, ROOM_MARGIN_EDGE
# End BluePilot

LANE_WIDTH_DEFAULT = 3.6  # m
LANE_WIDTH_CLIP = (2.8, 4.5)  # m
LOOKAHEAD_TIME = 1.5  # s
MIN_LOOKAHEAD = 10.0  # m
MIN_SPEED = 5.0  # m/s
LINE_STD = (0.2, 0.6)
POINT_STD = 0.1
YIELD = (0.2, 0.45)
CURB_GAP = (ROOM_MARGIN_EDGE, ROOM_MARGIN_EDGE + 0.3)  # BluePilot: m, body to a bare curb; no pull toward it, full pull
LINE_GAP = (ROOM_MARGIN / 2, ROOM_MARGIN)  # BluePilot: m, body to the line across from the curb; full pull off it, none
LEFT_CURVE_AIM = (0.35, 0.15)  # BluePilot: m right of the lane center in left curves with a line on the left, by speed:
LEFT_CURVE_AIM_V = (20.1, 24.6)  # m/s; up to 45 mph, from 55 mph
X_IDXS = np.array(ModelConstants.X_IDXS)


class Blendful:
  def __init__(self):
    self.lane_width = FirstOrderFilter(LANE_WIDTH_DEFAULT, 10.0, DT_MDL, initialized=False)
    self.width_seen = False  # BluePilot: both lines have been clear, so lane_width is a real one
    self.line_gone = FirstOrderFilter(np.zeros(2), 2.0, DT_MDL)
    self.line_probs_slow = FirstOrderFilter(np.zeros(2), 3.0, DT_MDL)
    self.line_probs = FirstOrderFilter(np.zeros(2), 0.5, DT_MDL)
    self.usual_offset = FirstOrderFilter(0.0, 10.0, DT_MDL, initialized=False)
    self.going_around = False
    self.since_turning = 0.0
    self.trust = 0.0
    self.line_trust = 0.0
    self.dk = 0.0 # delta kappa; difference between lane center and model plan
    self.l_prob = 0.0
    self.r_prob = 0.0
    self.model_curvature = 0.0
    self.smooth = 0.0 # smooths the correction target below .53 lat accel
    self.curvature = 0.0

  def update(self, model_output: dict[str, np.ndarray], v_ego: float, active: bool, model_curvature: float, enabled: bool = True,
             nudge: float = 0.0) -> float:  # BluePilot: nudge, left-positive m
    self.l_prob = self.r_prob = 0.0
    self.model_curvature = model_curvature
    if not enabled:
      if self.curvature or self.trust:
        self.__init__()
      return 0.0
    fading = not active or v_ego < MIN_SPEED
    if fading:
      self.trust = self.line_trust = 0.0
      self.usual_offset.initialized = False
      self.lane_width.initialized = self.width_seen  # BluePilot: a real width survives a stop, one frame can't replace it
      self.going_around = False
    target = 0.0 if fading else self._target(model_output, v_ego, model_curvature, nudge)
    target = self.smooth = self.smooth + (target - self.smooth) * DT_MDL / (DT_MDL + np.interp(abs(model_curvature) * v_ego ** 2, [0.18, 0.53], [0.5, DT_MDL]))
    build = 0.5 / max(v_ego, 1.0) ** 2 * DT_MDL  # jerk over 1 second
    release = (0.5 if fading else 2.0) / max(v_ego, 1.0) ** 2 * DT_MDL  # lets go fast, but past zero it builds like any other pull
    k = self.curvature
    self.curvature = float(np.clip(target, max(k - release, -build) if k > 0 else k - build, min(k + release, build) if k < 0 else k + build))
    return self.curvature

  def _target(self, model_output: dict[str, np.ndarray], v_ego: float, model_curvature: float, nudge: float = 0.0) -> float:
    lookahead = max(v_ego * LOOKAHEAD_TIME, MIN_LOOKAHEAD)
    lines = model_output['lane_lines'][0, :, :, 0]
    stds = model_output['lane_lines_stds'][0, :, :, 0]

    lone_weight = np.interp(abs(model_curvature) * v_ego ** 2, [0.18, 0.53], [0.5, 1.0])  # 0.5 on straights, 1.0 in curves
    probs = self.line_probs.update(model_output['lane_lines_prob'][0, 1::2][1:3])
    absent = (probs < 0.3) & (lone_weight > 0.5)
    gone = self.line_gone.update((model_output['lane_lines_prob'][0, 1::2][1:3] < 0.3).astype(float))
    missing = np.where(absent, 1.0, gone)
    dropping = bool(np.any((probs < 0.6 * self.line_probs_slow.update(model_output['lane_lines_prob'][0, 1::2][1:3])) & ~absent))
    l_prob = float(probs[0] * np.interp(np.interp(0.5 * lookahead, X_IDXS, stds[1]), LINE_STD, [1.0, 0.0]))
    r_prob = float(probs[1] * np.interp(np.interp(0.5 * lookahead, X_IDXS, stds[2]), LINE_STD, [1.0, 0.0]))
    self.l_prob, self.r_prob = l_prob, r_prob
    # one line steadily on its own still centers at lone_weight. a line that is disappearing gives control back to laneless
    if missing[1] > 0.8 and l_prob > 0.5:
      lane_trust = l_prob * lone_weight
    elif missing[0] > 0.8 and r_prob > 0.5:
      lane_trust = r_prob * lone_weight
    elif dropping:
      lane_trust = min(l_prob, r_prob)
    else:
      lane_trust = l_prob + r_prob - l_prob * r_prob
    if lone_weight > 0.5 and lane_trust < self.line_trust:
      lane_trust = self.line_trust + (lane_trust - self.line_trust) * DT_MDL / (lone_weight - 0.5 + DT_MDL)
    self.line_trust = lane_trust
    if lane_trust <= 0.0:
      self.trust = 0.0
      return 0.0
    if l_prob + r_prob <= 0.0:  # keep the last fit while trust lets go
      self.trust = min(self.trust, lane_trust)
      return float(self.trust * self.dk)

    win = (X_IDXS >= 0.5 * lookahead) & (X_IDXS <= 1.5 * lookahead)
    x = X_IDXS[win]
    # BluePilot: until both lines have been clear once, learn the width on one clear line. Upstream kept its 3.6 m guess
    # and aimed up to 0.45 m off center where the model reads a 2.7 m lane. After that only two clear lines count: on the
    # freeway a faint dashed line reads up to 1 m too far out, and the wider lane pulled the car toward it
    width = np.interp(lookahead, X_IDXS, lines[2]) - np.interp(lookahead, X_IDXS, lines[1])
    clear = l_prob * r_prob > 0.5
    self.width_seen = self.width_seen or clear
    if clear or not self.width_seen:
      self.lane_width.update(float(np.clip(width, *LANE_WIDTH_CLIP)))
    # End BluePilot
    half_width = self.lane_width.x / 2
    if l_prob * r_prob > 0.5:
      half_width = np.clip(lines[2, win] - lines[1, win], *LANE_WIDTH_CLIP) / 2
    l_var = stds[1, win] ** 2 / max(l_prob, 1e-4)
    r_var = stds[2, win] ** 2 / max(r_prob, 1e-4)
    center = (r_var * (lines[1, win] + half_width) + l_var * (lines[2, win] - half_width)) / (l_var + r_var)
    weight = 1.0 / (l_var * r_var / (l_var + r_var) + POINT_STD ** 2)

    # Fit curvature to place the plant in center: e ~ dk x^2 / 2
    plan_x = np.interp(x, model_output['plan'][0, :, 0], model_output['plan'][0, :, 1])
    plan_share = np.interp(abs(model_curvature) * lookahead ** 2 / 2, [0.5, 2.0], [0.3, 0.5]) # up to 50% plan y vs curvature parabola in sharp curves
    # BluePilot: the camera doesn't move straight off the car's nose in a curve (it is ahead of the rear axle), so the arc
    # starts in the direction the model says it moves. Without it the arc ends too far outside and Blendful pulls inside
    vx, vy = model_output['plan'][0, 0, Plan.VELOCITY][:2]
    arc = float(vy) / max(float(vx), MIN_SPEED) * x + model_curvature * x ** 2 / 2
    # nudge moves only the fit target (y is right-positive); going-around logic keeps the real center
    nudge = float(np.clip(nudge, -NUDGE_MAX, NUDGE_MAX))
    target_center = center - nudge
    # The model cuts the inside of left curves, close to the left line. Aim a little further out there,
    # less by any nudge: that shift leaves its own room on both sides
    if probs[0] > 0.5:
      left_curve = np.interp(-model_curvature * v_ego ** 2, [0.2, 0.6], [0.0, 1.0])  # side accel, m/s^2
      target_center = target_center + max(np.interp(v_ego, LEFT_CURVE_AIM_V, LEFT_CURVE_AIM) * left_curve - abs(nudge), 0.0)
    # End BluePilot
    path = (1 - plan_share) * arc + plan_share * plan_x
    error = np.clip(target_center - path, -1.0, 1.0)
    dk = 2.0 * np.sum(weight * error * x ** 2) / np.sum(weight * x ** 4)
    # BluePilot: halfway to a bare curb isn't the middle of a lane. Don't pull toward an unpainted edge the body is close
    # to, now or at the lookahead. Pulling away from it stays, and so does coming back off a line it is close to now
    side = int(dk > 0)
    if probs[side] < 0.5 and 'road_edges' in model_output and model_output['road_edges_stds'][0, side, 0, 0] < EDGE_MAX_STD:
      out = 1 if side else -1
      edge = model_output['road_edges'][0, side, :, 0]
      curb = min(out * edge[0], out * (np.interp(lookahead, X_IDXS, edge) - np.interp(lookahead, x, path))) - BODY_WIDTH / 2
      line = -out * lines[2 - side, 0] - BODY_WIDTH / 2
      dk *= max(np.interp(curb, CURB_GAP, [0.0, 1.0]), np.interp(line, LINE_GAP, [1.0, 0.0]) if probs[1 - side] > 0.5 else 0.0)
    # End BluePilot

    # A model planning to end up further from its usual spot in the lane than the plant is now is likely going around something
    hw_now = np.clip(lines[2, 0] - lines[1, 0], *LANE_WIDTH_CLIP) / 2 if l_prob * r_prob > 0.5 else self.lane_width.x / 2
    center_now = (l_prob * (lines[1, 0] + hw_now) + r_prob * (lines[2, 0] - hw_now)) / (l_prob + r_prob)
    plan_y = np.interp(lookahead, model_output['plan'][0, :, 0], model_output['plan'][0, :, 1])
    offset = plan_y - np.interp(lookahead, x, center)
    if min(gone) > 0.5:  # both lines gone: turns, intersections, relearn ideal model position
      self.usual_offset.initialized = False
    usual = self.usual_offset.x if self.usual_offset.initialized else offset
    swerve = abs(offset - usual) - 0.25 * abs(model_curvature) * lookahead ** 2 / 2
    away = swerve - abs(-center_now - usual)
    lane_curvature = 2.0 * np.polyfit(x, center, 2)[0]
    inside_curve = abs(lane_curvature) * lookahead ** 2 / 2 > 0.1 and (offset - usual) * lane_curvature > 0
    self.since_turning = 0.0 if abs(model_curvature) * lookahead ** 2 / 2 > 0.5 else self.since_turning + DT_MDL
    if inside_curve:
      self.going_around = False
    elif away > YIELD[0] and self.since_turning > 2.0:
      self.going_around = True
    elif swerve < YIELD[0] / 2:
      self.going_around = False
    self.usual_offset.update_alpha(20.0 if self.going_around else 10.0)
    self.usual_offset.update(offset)

    if inside_curve:
      lane_trust *= np.interp(abs(offset) - abs(center_now) - 0.25 * abs(model_curvature) * lookahead ** 2 / 2, (0.5, 1.0), [1.0, 0.0])
    else:
      lane_trust *= np.interp(swerve, (YIELD[0] / 2, YIELD[0]), [1.0, 0.0]) if self.going_around else np.interp(away, YIELD, [1.0, 0.0])

    if lane_trust < self.trust:
      dk = float(np.clip(dk, min(self.dk, 0.0), max(self.dk, 0.0)))
    self.trust = lane_trust if lane_trust < self.trust else self.trust + (lane_trust - self.trust) * DT_MDL / (1.5 + DT_MDL)
    self.dk = dk
    return float(self.trust * dk)
