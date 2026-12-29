"""BluePilot: on a TRON Ford the lane centering button alone turns steering on and off, whatever cruise is doing."""
from opendbc.car import structs
from opendbc.car.ford.values import FordFlags
from openpilot.common.test import OpenpilotTestCase
from openpilot.sunnypilot.mads.helpers import MadsSteeringModeOnBrake
from openpilot.sunnypilot.mads.mads import ModularAssistiveDrivingSystem
from openpilot.sunnypilot.mads.tests.test_mads_steering_mode import make_car_state, make_mads, run_frames

ButtonType = structs.CarState.ButtonEvent.Type


class TestLaneCenteringButton(OpenpilotTestCase):
  def setup(self, mocker, flags=FordFlags.TRON):
    _, sd = make_mads(mocker, MadsSteeringModeOnBrake.REMAIN_ACTIVE)
    sd.CP.brand, sd.CP.flags = "ford", int(flags)
    sd.CS_prev = self.car(main=False)
    return ModularAssistiveDrivingSystem(sd), sd

  @staticmethod
  def car(main, press=False):
    cs = make_car_state(v_ego=5.)
    cs.cruiseState.available = main
    if press:
      cs.buttonEvents = [structs.CarState.ButtonEvent(pressed=True, type=ButtonType.lkas)]
    return cs

  def test_turns_steering_on_and_off_with_cruise_off(self, mocker):
    mads, sd = self.setup(mocker)
    run_frames(mads, sd, self.car(main=False, press=True))
    self.assertTrue(mads.active)
    run_frames(mads, sd, self.car(main=False), n=300)
    self.assertTrue(mads.active)
    run_frames(mads, sd, self.car(main=False, press=True))
    self.assertFalse(mads.enabled)

  def test_steering_stays_on_while_cruise_comes_on(self, mocker):
    mads, sd = self.setup(mocker)
    run_frames(mads, sd, self.car(main=False, press=True))
    run_frames(mads, sd, self.car(main=True), n=10)   # standby: too slow for Ford's cruise
    self.assertTrue(mads.active)
    sd.enabled = True                                 # and then engaged
    run_frames(mads, sd, self.car(main=True), n=10)
    self.assertTrue(mads.active)
    run_frames(mads, sd, self.car(main=True, press=True))
    self.assertFalse(mads.enabled)

  def test_switching_cruise_all_the_way_off_ends_steering(self, mocker):
    # the panda withdraws steering when cruise main goes off, so this must too; the button brings it back
    mads, sd = self.setup(mocker)
    run_frames(mads, sd, self.car(main=True, press=True))
    self.assertTrue(mads.active)
    run_frames(mads, sd, self.car(main=False))
    self.assertFalse(mads.enabled)
    run_frames(mads, sd, self.car(main=False, press=True))
    self.assertTrue(mads.active)

  def test_other_fords_still_need_cruise_main(self, mocker):
    mads, sd = self.setup(mocker, flags=FordFlags.CANFD)
    run_frames(mads, sd, self.car(main=False, press=True))
    self.assertFalse(mads.enabled)
