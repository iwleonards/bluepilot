import os
import socket
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from opendbc.car.structs import car
import openpilot.cereal.messaging as messaging
from openpilot.cereal import log
from openpilot.common.basedir import BASEDIR
from openpilot.common.params import Params
from openpilot.selfdrive.selfdrived.events import EVENTS, EventName
from openpilot.sunnypilot.selfdrive.ui import quiet_mode
from openpilot.sunnypilot.selfdrive.selfdrived.events_base import ET, Alert
from openpilot.selfdrive.ui.bp import soundd_bp
from openpilot.selfdrive.ui.bp.lib.custom_sound import (
  CUSTOM_SOUNDS_ENABLED_PARAM,
  CUSTOM_SOUNDS_SELECTION_PARAM,
  CustomSoundSelection,
)
from openpilot.selfdrive.ui.bp.soundd_bp import (
  SOUND_PACK_FILES,
  SounddBP,
  _get_output_device,
  _load_mono_sound,
  _requested_sound_selection,
  get_test_control_socket_path,
)

from openpilot.selfdrive.ui.soundd import SAMPLE_BUFFER, SAMPLE_RATE


AudibleAlert = car.CarControl.HUDControl.AudibleAlert


class FakeParams:
  def __init__(self, enabled: bool, selection: int):
    self.enabled = enabled
    self.selection = selection

  def get_bool(self, key: str) -> bool:
    assert key == CUSTOM_SOUNDS_ENABLED_PARAM
    return self.enabled

  def get(self, key: str):
    assert key == CUSTOM_SOUNDS_SELECTION_PARAM
    return self.selection


def _custom_params(tmp_path, selection: CustomSoundSelection = CustomSoundSelection.TESLA) -> Params:
  params = Params(str(tmp_path))
  params.put_bool(CUSTOM_SOUNDS_ENABLED_PARAM, True, block=True)
  params.put(CUSTOM_SOUNDS_SELECTION_PARAM, int(selection), block=True)
  return params


class TestSounddBP(unittest.TestCase):
  def setUp(self):
    tmp = tempfile.TemporaryDirectory()
    self.addCleanup(tmp.cleanup)
    self.tmp_path = Path(tmp.name)
    self.enter(mock.patch.dict(os.environ))  # restores the environment after each test

  def enter(self, patcher):
    patcher.start()
    self.addCleanup(patcher.stop)

  def patch(self, target, name, value):
    self.enter(mock.patch.object(target, name, value))

  def test_output_device_override(self):
    os.environ.pop(soundd_bp.SOUND_OUTPUT_DEVICE_ENV, None)
    assert _get_output_device() is None
    os.environ[soundd_bp.SOUND_OUTPUT_DEVICE_ENV] = "5"
    assert _get_output_device() == 5
    os.environ[soundd_bp.SOUND_OUTPUT_DEVICE_ENV] = "MacBook Pro Speakers"
    assert _get_output_device() == "MacBook Pro Speakers"

  def test_sound_only_control_channel(self):
    params = Params(str(self.tmp_path / "params"))
    self.patch(quiet_mode, "Params", lambda: params)
    os.environ["OPENPILOT_PREFIX"] = f"bp_sound_test_{self.tmp_path.name}"
    os.environ[soundd_bp.SOUND_TEST_CONTROL_ENV] = "1"

    daemon = SounddBP()
    path = get_test_control_socket_path()
    try:
      with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as test_socket:
        test_socket.sendto(b"engage", path)

      class ReplayState:
        updated = {"selfdriveState": False}
        recv_time = {"selfdriveState": time.monotonic()}

      daemon.get_audible_alert(ReplayState())
      assert daemon.current_alert == AudibleAlert.engage
      assert daemon.current_volume == soundd_bp.MAX_VOLUME
      assert daemon._test_alert_active

      daemon.current_volume = 0.1
      daemon.current_sound_frame = len(daemon.loaded_sounds[AudibleAlert.engage]) - 1
      daemon.get_audible_alert(ReplayState())
      assert daemon.current_alert == AudibleAlert.engage
      assert daemon.current_volume == soundd_bp.MAX_VOLUME

      daemon.current_sound_frame += 1
      daemon.get_audible_alert(ReplayState())
      assert daemon.current_alert == AudibleAlert.none
      assert not daemon._test_alert_active
    finally:
      daemon.close()
    assert not os.path.exists(path)

  def _play(self, daemon, sound, alert_type: str, seconds: float) -> np.ndarray:
    """What soundd plays over that time while selfdrived sends this sound and alert type."""
    msg = messaging.new_message("selfdriveState")
    msg.selfdriveState.alertSound = sound
    msg.selfdriveState.alertType = alert_type
    state = messaging.log_from_bytes(msg.to_bytes()).selfdriveState
    sm = mock.MagicMock()
    sm.updated = {"selfdriveState": True}
    sm.__getitem__.return_value = state
    out = []
    for _ in range(round(seconds * SAMPLE_RATE / SAMPLE_BUFFER)):
      daemon.get_audible_alert(sm)
      out.append(daemon.get_sound_data(SAMPLE_BUFFER))
    return np.concatenate(out)

  def _quiet_daemon(self) -> SounddBP:
    params = Params(str(self.tmp_path / "params"))
    params.put_bool("QuietMode", True, block=True)
    self.patch(quiet_mode, "Params", lambda: params)
    daemon = SounddBP()
    daemon.current_volume = 1.0
    return daemon

  def test_turn_exceeds_limit_chimes_once(self):
    """In Quiet Mode too: one pass of the chime however long the alert stays up, and again for the next alert."""
    daemon = self._quiet_daemon()
    chime = daemon.loaded_sounds[AudibleAlert.promptRepeat]
    alert = "steerSaturated/" + ET.WARNING
    for gap in (2.0, 0.2):  # the second alert starts before the silent rest of the first one's pass is over
      out = self._play(daemon, AudibleAlert.promptRepeat, alert, 2.5)
      np.testing.assert_allclose(out[:len(chime)], chime)
      self.assertFalse(np.any(out[len(chime):]))
      self.assertFalse(np.any(self._play(daemon, AudibleAlert.none, "", gap)))
    self.assertTrue(np.any(self._play(daemon, AudibleAlert.promptRepeat, alert, 0.5)))

  def test_a_skipped_camera_frame_chimes_once(self):
    """The error lasts 0.06 s but its alert stays up for 2 s. If it does last, the immediate alarm repeats as always."""
    daemon = self._quiet_daemon()
    alert = "locationdTemporaryError/" + ET.SOFT_DISABLE
    chime = daemon.loaded_sounds[AudibleAlert.warningSoft]
    out = self._play(daemon, AudibleAlert.warningSoft, alert, 2.5)
    np.testing.assert_allclose(out[:len(chime)], chime)
    self.assertFalse(np.any(out[len(chime):]))
    alarm = daemon.loaded_sounds[log.SelfdriveState.AudibleAlert.warningImmediateSystem]
    out = self._play(daemon, log.SelfdriveState.AudibleAlert.warningImmediateSystem, alert, 4 * len(alarm) / SAMPLE_RATE)
    np.testing.assert_allclose(out[:3 * len(alarm)], np.tile(alarm, 3))

  def test_other_repeating_alerts_still_repeat(self):
    daemon = self._quiet_daemon()
    chime = daemon.loaded_sounds[AudibleAlert.promptRepeat]
    self._play(daemon, AudibleAlert.promptRepeat, "steerSaturated/" + ET.WARNING, 2.5)
    for sound, alert in ((AudibleAlert.promptRepeat, "speedTooHigh/" + ET.WARNING), (AudibleAlert.warningSoft, "steerTempUnavailable/" + ET.SOFT_DISABLE)):
      out = self._play(daemon, sound, alert, 3 * len(chime) / SAMPLE_RATE)
      self.assertTrue(np.any(out[-len(chime):]), alert)

  def test_custom_sound_param_gate(self):
    assert _requested_sound_selection(FakeParams(False, CustomSoundSelection.TESLA)) is None
    assert _requested_sound_selection(FakeParams(True, CustomSoundSelection.COMMA_4)) == CustomSoundSelection.COMMA_4
    assert _requested_sound_selection(FakeParams(True, CustomSoundSelection.COMMA_3X)) == CustomSoundSelection.COMMA_3X
    assert _requested_sound_selection(FakeParams(True, CustomSoundSelection.TESLA)) == CustomSoundSelection.TESLA
    assert _requested_sound_selection(FakeParams(True, 99)) == CustomSoundSelection.COMMA_4

  def test_custom_sound_assets_are_soundd_compatible(self):
    for sound_files in SOUND_PACK_FILES.values():
      for path in sound_files.values():
        samples = _load_mono_sound(path)
        assert samples.dtype == np.float32
        assert samples.size > 0
        assert np.any(samples)

  def test_tesla_sound_assets_have_device_speaker_frequency_content(self):
    # The original Tesla engagement captures are almost entirely below 500 Hz
    # and can be inaudible on the device speakers. Keep most of every prepared
    # Tesla asset above that range.
    for path in SOUND_PACK_FILES[CustomSoundSelection.TESLA].values():
      samples = _load_mono_sound(path)
      spectrum = np.abs(np.fft.rfft(samples * np.hanning(samples.size))) ** 2
      frequencies = np.fft.rfftfreq(samples.size, 1 / soundd_bp.SAMPLE_RATE)
      total_energy = float(np.sum(spectrum))
      device_audible_energy = float(np.sum(spectrum[frequencies >= 500]))

      assert total_energy > 0
      assert device_audible_energy / total_energy > 0.75

  def test_parking_brake_and_gear_no_entry_events_use_refusal_alert(self):
    for event in (EventName.parkBrake, EventName.wrongGear, EventName.reverseGear):
      alert = EVENTS[event][ET.NO_ENTRY]
      assert isinstance(alert, Alert)
      assert alert.audible_alert == AudibleAlert.refuse

  def test_soundd_bp_replaces_tesla_sound_pack(self):
    params = _custom_params(self.tmp_path)
    self.patch(quiet_mode, "Params", lambda: params)

    daemon = SounddBP()
    for alert, path in SOUND_PACK_FILES[CustomSoundSelection.TESLA].items():
      expected = _load_mono_sound(path)
      np.testing.assert_array_equal(daemon.loaded_sounds[alert], expected)

  def test_soundd_bp_loads_each_comma_sound_pack(self):
    stock_refuse = _load_mono_sound(os.path.join(BASEDIR, "openpilot", "selfdrive", "assets", "sounds", "refuse.wav"))
    for selection in (CustomSoundSelection.COMMA_4, CustomSoundSelection.COMMA_3X):
      params = _custom_params(self.tmp_path / selection.name, selection)
      self.patch(quiet_mode, "Params", lambda params=params: params)
      daemon = SounddBP()
      for alert, path in SOUND_PACK_FILES[selection].items():
        np.testing.assert_array_equal(daemon.loaded_sounds[alert], _load_mono_sound(path))
      np.testing.assert_array_equal(daemon.loaded_sounds[AudibleAlert.refuse], stock_refuse)

  def test_soundd_bp_falls_back_to_stock_on_asset_error(self):
    params = _custom_params(self.tmp_path)
    self.patch(quiet_mode, "Params", lambda: params)
    missing_files = {
      alert: str(self.tmp_path / "missing" / os.path.basename(path))
      for alert, path in SOUND_PACK_FILES[CustomSoundSelection.TESLA].items()
    }
    self.enter(mock.patch.dict(soundd_bp.SOUND_PACK_FILES, {CustomSoundSelection.TESLA: missing_files}))

    daemon = SounddBP()
    stock_files = {
      AudibleAlert.engage: "engage.wav",
      AudibleAlert.disengage: "disengage.wav",
      AudibleAlert.refuse: "refuse.wav",
    }
    for alert, filename in stock_files.items():
      stock_sound = _load_mono_sound(os.path.join(BASEDIR, "openpilot", "selfdrive", "assets", "sounds", filename))
      np.testing.assert_array_equal(daemon.loaded_sounds[alert], stock_sound)
