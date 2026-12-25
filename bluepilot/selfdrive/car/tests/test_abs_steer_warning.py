"""Ford's steering module stops steering during ABS braking: a message without the alarm while your foot is on the brake."""
import unittest

from opendbc.car.ford.values import CAR
from opendbc.car.structs import car
from openpilot.cereal import log
from openpilot.common.realtime import DT_CTRL
from openpilot.selfdrive.car.car_events import CarEvents
from openpilot.selfdrive.selfdrived.events import EVENTS, ET
from openpilot.sunnypilot.selfdrive.ui.quiet_mode import ALERTS_ALWAYS_PLAY

EventName = log.OnroadEvent.EventName
LOUD, SILENT = EventName.steerTempUnavailable, EventName.steerTempUnavailableSilent


def warnings(*phases):
  """The steering warning in each frame, for phases of (seconds, fault, brake, abs)."""
  events, CC, out = CarEvents(car.CarParams(brand="ford", carFingerprint=CAR.FORD_F_150_MK14_5)), car.CarControl(), []
  prev = car.CarState(vEgo=20.)
  for seconds, fault, brake, abs_active in ((3., False, False, False), *phases):
    for _ in range(round(seconds / DT_CTRL)):
      CS = car.CarState(vEgo=20., steerFaultTemporary=fault, brakePressed=brake, espActive=abs_active)
      names = events.update(CS, prev, CC).names
      out.append(LOUD if LOUD in names else SILENT if SILENT in names else None)
      prev = CS
  return out[round(3. / DT_CTRL):]


class TestAbsSteerWarning(unittest.TestCase):
  def test_abs_stop_shows_the_message_without_the_alarm(self):
    # a 2025 F-150 stop from 53 mph: ABS 0.12 s before the fault, off 0.44 s into it, steering back at 1.2 s
    out = warnings((.12, False, True, True), (.44, True, True, True), (.76, True, True, False), (1., False, True, False))
    self.assertEqual(set(out[12:132]), {SILENT})
    self.assertEqual(set(out[:12] + out[132:]), {None})

  def test_long_abs_stop_stays_silent(self):
    self.assertEqual(set(warnings((.1, False, True, True), (6., True, True, True), (1., True, True, False))[10:]), {SILENT})

  def test_alarm_when_steering_does_not_come_back(self):
    out = warnings((.1, False, True, True), (.5, True, True, True), (4., True, True, False))
    self.assertEqual(out[10 + 50 + 150], SILENT)
    self.assertEqual(set(out[10 + 50 + 200:]), {LOUD})

  def test_alarm_when_the_brake_is_released(self):
    out = warnings((.1, False, True, True), (.5, True, True, True), (.5, True, False, False))
    self.assertEqual(set(out[60:]), {LOUD})

  def test_alarm_without_abs_or_brake(self):
    for brake, abs_active in ((True, False), (False, True), (False, False)):
      self.assertEqual(set(warnings((1., True, brake, abs_active))), {LOUD}, (brake, abs_active))

  def test_quiet_mode_mutes_the_message(self):
    self.assertNotIn(EVENTS[SILENT][ET.WARNING].audible_alert, ALERTS_ALWAYS_PLAY)


if __name__ == "__main__":
  unittest.main()
