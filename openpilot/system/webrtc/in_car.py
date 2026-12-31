"""Read-only driving UI snapshots for the live WebRTC data channel."""
from __future__ import annotations

import json
import os
import time

from openpilot.cereal import messaging
from openpilot.common.basedir import BASEDIR
from openpilot.common.params import Params

with open(os.path.join(BASEDIR, "openpilot/selfdrive/selfdrived/alerts_offroad.json")) as _f:
  OFFROAD_ALERTS = json.load(_f)


def offroad_alerts(params) -> list[dict]:
  """The active offroad alerts as the device UI shows them, with their extra text filled in."""
  alerts = []
  for key, definition in OFFROAD_ALERTS.items():
    alert = params.get(key)
    if isinstance(alert, dict) and isinstance(alert.get('text'), str) and alert['text']:
      alerts.append({'key': key, 'text': alert['text'].replace('%1', str(alert.get('extra', ''))), 'severity': definition.get('severity', 0)})
  return alerts


SERVICES = ['deviceState', 'carState', 'selfdriveState', 'driverMonitoringState', 'extrinsicsCalibration',
            'modelV2', 'carOutput', 'narrowRoadCameraState', 'wideRoadCameraState']
FIELDS = {
  'deviceState': ['deviceType', 'started', 'usbState', 'networkType', 'thermalStatus', 'gpuTempC', 'cpuTempC', 'freeSpacePercent'],
  'carState': ['vEgo', 'vEgoCluster', 'vCruiseCluster', 'steeringAngleDeg', 'leftBlinker', 'rightBlinker'],
  'selfdriveState': ['enabled', 'state', 'alertText1', 'alertText2', 'alertSize', 'alertStatus', 'alertType', 'alertHudVisual'],
  'driverMonitoringState': ['activePolicy', 'isRHD', 'alertLevel', 'lockout', 'lockoutMinutesRemaining', 'visionPolicyState'],
  'extrinsicsCalibration': ['rpyCalib', 'wideFromDeviceEuler', 'calStatus', 'height'],
  'modelV2': ['position', 'laneLines', 'laneLineProbs', 'roadEdges', 'roadEdgeStds'],
  'narrowRoadCameraState': ['sensor'],
  'wideRoadCameraState': ['sensor'],
}


class InCarTelemetry:
  def __init__(self):
    self.params = Params()
    self.sm = messaging.SubMaster(SERVICES)
    self.was_started = False
    self.started_at = 0.0
    self.wide = False
    self.alerts = []
    self.alerts_updated = 0.0
    self._alerts_params_mtime: int | None = None
    self._service_cache: dict[str, tuple[int, dict | None]] = {}
    self._confidence_cache: tuple[int, float | None] = (-1, None)
    self._params_dir = self.params.get_param_path()
    self._params_mtime: int | None = None
    self._is_metric = False
    self._always_on_dm = False

  def _refresh_params(self) -> None:
    try:
      mtime = os.stat(self._params_dir).st_mtime_ns
    except OSError:
      mtime = None
    if mtime is None or mtime != self._params_mtime:
      self._is_metric = self.params.get_bool('IsMetric')
      self._always_on_dm = self.params.get_bool('AlwaysOnDM')
      self._params_mtime = mtime

  @staticmethod
  def _extract_service(name: str, msg, fields: list[str]) -> dict | None:
    if name == 'modelV2':
      # Avoid serializing all of ModelDataV2 (~85% unused fields) at 20 Hz.
      if not (len(msg.position.x) and len(msg.laneLines) and len(msg.laneLineProbs) and len(msg.roadEdges) and len(msg.roadEdgeStds)):
        return None
      return {
        'position': msg.position.to_dict(),
        'laneLines': [line.to_dict() for line in msg.laneLines],
        'laneLineProbs': list(msg.laneLineProbs),
        'roadEdges': [edge.to_dict() for edge in msg.roadEdges],
        'roadEdgeStds': list(msg.roadEdgeStds),
      }
    if name == 'carState':
      return {
        'vEgo': msg.vEgo,
        'vEgoCluster': msg.vEgoCluster,
        'vCruiseCluster': msg.vCruiseCluster,
        'steeringAngleDeg': msg.steeringAngleDeg,
        'leftBlinker': msg.leftBlinker,
        'rightBlinker': msg.rightBlinker,
      }
    values = msg.to_dict()
    if name == 'deviceState':
      values['usbState'] = {'connected': msg.usbState.connected}
    if name == 'extrinsicsCalibration' and not all(key in values for key in ('rpyCalib', 'wideFromDeviceEuler', 'calStatus')):
      return None
    return {key: values[key] for key in fields if key in values}

  def snapshot(self) -> dict:
    self.sm.update(0)
    now = time.monotonic()
    self._refresh_params()
    services = {}
    for name, fields in FIELDS.items():
      if not self.sm.seen[name]:
        continue
      mono_ns = self.sm.logMonoTime[name]
      age = max(0, now - mono_ns / 1e9)
      max_age = 5 if name == 'deviceState' else 0.5 if name in ('carState', 'selfdriveState', 'driverMonitoringState', 'modelV2') else 2
      if age > max_age or not self.sm.valid[name]:
        continue
      cached = self._service_cache.get(name)
      if cached is not None and cached[0] == mono_ns:
        entry = cached[1]
      else:
        entry = self._extract_service(name, self.sm[name], fields)
        self._service_cache[name] = (mono_ns, entry)
      if entry is not None:
        services[name] = entry
    ds = services.get('deviceState', {})
    started = ds.get('started', False)
    if started and not self.was_started:
      self.started_at = now
    model_mono = self.sm.logMonoTime['modelV2']
    model_seen = self.sm.seen['modelV2'] and model_mono / 1e9 > self.started_at
    model_fresh = model_seen and self.sm.valid['modelV2'] and now - model_mono / 1e9 < 1
    self.was_started = started
    alert = services.get('selfdriveState')
    if started and alert is None:
      ss_time = self.sm.logMonoTime['selfdriveState'] / 1e9
      if ss_time < self.started_at and now - self.started_at > 10:
        alert = {'alertText1': 'openpilot Unavailable', 'alertText2': 'Waiting to start', 'alertSize': 'mid', 'alertStatus': 'normal'}
      elif ss_time >= self.started_at and now - ss_time > 5:
        take_control = self.sm['selfdriveState'].enabled and now - ss_time < 15
        alert = {'alertText1': 'TAKE CONTROL IMMEDIATELY' if take_control else 'System Unresponsive',
                 'alertText2': 'System Unresponsive' if take_control else 'Reboot Device', 'alertSize': 'full', 'alertStatus': 'critical',
                 'alertHudVisual': 'steerRequired'}
    if alert:
      alert = {key: value for key, value in alert.items() if key.startswith('alert')}
    confidence = None
    if model_fresh:
      if self._confidence_cache[0] == model_mono:
        confidence = self._confidence_cache[1]
      else:
        predictions = self.sm['modelV2'].meta.disengagePredictions
        confidence = (1 - max(predictions.brakeDisengageProbs or [1])) * (1 - max(predictions.steerOverrideProbs or [1]))
        self._confidence_cache = (model_mono, confidence)
    torque = None
    if self.sm.seen['carOutput'] and self.sm.valid['carOutput'] and now - self.sm.logMonoTime['carOutput'] / 1e9 < 1:
      torque = -self.sm['carOutput'].actuatorsOutput.torque
    if now - self.alerts_updated > 1:
      if started:
        self.alerts = []
        self._alerts_params_mtime = None
      elif self._params_mtime is None or self._params_mtime != self._alerts_params_mtime:
        self.alerts = [{**alert, 'text': alert['text'][:1024]} for alert in offroad_alerts(self.params)]
        self.alerts.sort(key=lambda alert: -alert['severity'])
        self._alerts_params_mtime = self._params_mtime
      self.alerts_updated = now
    car = services.get('carState', {})
    if car.get('vEgo', 0) < 5:
      self.wide = True
    elif car.get('vEgo', 0) > 10:
      self.wide = False
    camera = 'wideRoad' if self.wide else 'road'
    return {'services': services, 'confidence': confidence, 'torque': torque,
            'alert': alert, 'offroadAlerts': self.alerts if not started else [], 'camera': camera,
            'isMetric': self._is_metric, 'alwaysOnDM': self._always_on_dm}
