import ast
import inspect
import unittest
from unittest import mock

import openpilot.selfdrive.controls.radard as radard
from opendbc.car.ford.interface import CarInterface
from opendbc.car.ford.values import CAR
from openpilot.bluepilot.selfdrive.controls.radar import radard_bp
from openpilot.bluepilot.selfdrive.controls.radar.lane_nudge import Output
from openpilot.cereal import messaging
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


class TestCameraFirst(unittest.TestCase):
  def test_only_the_leads_run_at_realtime_priority(self):
    """camerad and the kernel's camera work run at normal priority on this core: they wait behind anything realtime."""
    done: list[str] = []
    sm = mock.MagicMock()
    sm.all_checks.return_value = True

    def wait():
      done.append('wait')
      if done.count('wait') == 3:
        raise KeyboardInterrupt
    sm.update.side_effect = wait
    nudge = mock.MagicMock()
    nudge.return_value.update.side_effect = lambda i: done.append('nudge') or Output()
    leads = mock.MagicMock()
    leads.return_value.publish.side_effect = lambda pm: done.append('leads')
    with mock.patch.object(radard_bp, 'submaster', return_value=sm), mock.patch.object(radard_bp, 'messaging', wraps=messaging) as msgs, \
         mock.patch.object(radard_bp, 'CanBus'), mock.patch.object(radard_bp, 'MrrTracker'), mock.patch.object(radard_bp, 'LaneNudge', nudge), \
         mock.patch.object(radard_bp, 'inputs_from_msgs'), mock.patch.object(radard, 'RadarD', leads), \
         mock.patch('os.sched_setscheduler', side_effect=lambda *a: done.append('realtime')), \
         mock.patch.object(radard_bp, 'drop_realtime', side_effect=lambda: done.append('normal'), create=True):
      msgs.sub_sock, msgs.PubMaster, msgs.drain_sock_raw = mock.MagicMock(), mock.MagicMock(), mock.MagicMock(return_value=[])
      with self.assertRaises(KeyboardInterrupt):
        radard_bp.main(mock.MagicMock(), mock.MagicMock())
    cycle = ['realtime', 'wait', 'leads', 'normal', 'nudge']
    self.assertEqual(done, cycle * 2 + ['realtime', 'wait'])


if __name__ == "__main__":
  unittest.main()
