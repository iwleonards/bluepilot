import ast
import inspect
import unittest

import openpilot.selfdrive.controls.radard as radard
from opendbc.car.ford.interface import CarInterface
from opendbc.car.ford.values import CAR
from openpilot.bluepilot.selfdrive.controls.radar import radard_bp
from openpilot.common.params import Params
from openpilot.selfdrive.ui.bp.lib.vehicle_support import canfd_radar_supported


def _stock_services() -> list[str]:
  """The services stock radard.main subscribes to, read from its source."""
  for node in ast.walk(ast.parse(inspect.getsource(radard.main))):
    if isinstance(node, ast.Call) and getattr(node.func, "attr", None) == "SubMaster" and isinstance(node.args[0], ast.List):
      return [ast.literal_eval(e) for e in node.args[0].elts]
  raise AssertionError("radard.main has no SubMaster")


class TestRadardBP(unittest.TestCase):
  def test_the_same_services_as_stock_radard(self):
    """radarState's validity rests on stock radard's services: if upstream changes them, this copy must follow."""
    self.assertEqual(radard_bp.STOCK_SERVICES, _stock_services())

  def test_radar_state_is_valid_without_the_nudges_services(self):
    """RadarD.update takes radarState.valid from all_checks(): a late or invalid carControl or modelDataV2SP, read by the
    nudge only, leaves it valid, as on stock radard; any of stock radard's services still makes it invalid."""
    sm = radard_bp.submaster()
    for s in sm.services:
      sm.alive[s] = sm.freq_ok[s] = sm.valid[s] = s in radard_bp.STOCK_SERVICES
    self.assertTrue(sm.all_checks())
    for s in radard_bp.STOCK_SERVICES:
      for check in (sm.alive, sm.freq_ok, sm.valid):
        check[s] = False
        self.assertFalse(sm.all_checks(), s)
        check[s] = True

  def test_runs_on_every_car_the_menu_offers_it_on(self):
    """With Move Over for Trucks on, radard runs it on the cars the settings menus offer it on, and on no other. The
    2024-26 F-150 has the front radar on bus 1 but no radar DBC (radarUnavailable), and the menus offer it there."""
    params = Params()
    params.put_bool("BPLaneNudge", True, block=True)
    self.addCleanup(params.remove, "BPLaneNudge")
    for car in CAR:
      with self.subTest(car=car):
        CP = CarInterface.get_non_essential_params(car)
        self.assertEqual(radard_bp.lane_nudge_enabled(CP), canfd_radar_supported(CP))

  def test_off_with_the_setting_off(self):
    Params().put_bool("BPLaneNudge", False, block=True)
    self.assertFalse(radard_bp.lane_nudge_enabled(CarInterface.get_non_essential_params(CAR.FORD_F_150_MK14_5)))


if __name__ == "__main__":
  unittest.main()
