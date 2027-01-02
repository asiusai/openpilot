"""Read-only driving UI snapshots for the live WebRTC data channel."""
from __future__ import annotations

import base64
from collections import deque
import json
import os
import time

from openpilot.cereal import messaging
from openpilot.common.basedir import BASEDIR
from openpilot.common.params import Params
from openpilot.system.webrtc.device.messaging import CerealOutgoingMessageProxy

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
      def path(points):
        return {'x': list(points.x), 'y': list(points.y), 'z': list(points.z)}
      return {
        'position': path(msg.position),
        'laneLines': [path(line) for line in msg.laneLines],
        'laneLineProbs': list(msg.laneLineProbs),
        'roadEdges': [path(edge) for edge in msg.roadEdges],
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
    if name in ('narrowRoadCameraState', 'wideRoadCameraState'):
      return {'sensor': str(msg.sensor)}
    if name == 'selfdriveState':
      return {
        'enabled': msg.enabled,
        'state': str(msg.state),
        'alertText1': msg.alertText1,
        'alertText2': msg.alertText2,
        'alertSize': str(msg.alertSize),
        'alertStatus': str(msg.alertStatus),
        'alertType': msg.alertType,
        'alertHudVisual': str(msg.alertHudVisual),
      }
    if name == 'deviceState':
      return {
        'deviceType': str(msg.deviceType),
        'started': msg.started,
        'usbState': {'connected': msg.usbState.connected},
        'networkType': str(msg.networkType),
        'thermalStatus': str(msg.thermalStatus),
        'gpuTempC': list(msg.gpuTempC),
        'cpuTempC': list(msg.cpuTempC),
        'freeSpacePercent': msg.freeSpacePercent,
      }
    if name == 'driverMonitoringState':
      out = {
        'activePolicy': str(msg.activePolicy),
        'isRHD': msg.isRHD,
        'alertLevel': str(msg.alertLevel),
        'lockout': msg.lockout,
        'lockoutMinutesRemaining': msg.lockoutMinutesRemaining,
      }
      if msg._has('visionPolicyState'):
        vision = msg.visionPolicyState
        state = {}
        for field in ('faceDetected', 'isDistracted', 'awarenessPercent'):
          if vision._has(field):
            state[field] = getattr(vision, field)
        if vision._has('pose'):
          pose = vision.pose
          state['pose'] = {field: getattr(pose, field) for field in ('pitch', 'yaw') if pose._has(field)}
        out['visionPolicyState'] = state
      return out
    if name == 'extrinsicsCalibration':
      if not (msg._has('rpyCalib') and msg._has('wideFromDeviceEuler')):
        return None
      out = {
        'rpyCalib': list(msg.rpyCalib),
        'wideFromDeviceEuler': list(msg.wideFromDeviceEuler),
        'calStatus': str(msg.calStatus),
      }
      if msg._has('height'):
        out['height'] = list(msg.height)
      return out
    values = msg.to_dict()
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


class AsiusOutgoingMessageProxy(CerealOutgoingMessageProxy):
  """CerealOutgoingMessageProxy with loss-free CAN streaming and fingerprint-only carParams for Cabana Live."""
  def __init__(self, services: list[str], enabled: bool = True, raw: bool = False):
    self.can_sock = None
    self.can_sequence = 0
    self.can_pending: deque[tuple[int, int]] = deque()
    self.can_pending_bytes = 0
    if not raw and "can" in services:
      self.can_sock = messaging.sub_sock("can", conflate=False, timeout=0)
      super().__init__([s for s in services if s != "can"], enabled=enabled, raw=False)
      self.services = list(services)
    else:
      super().__init__(services, enabled=enabled, raw=raw)

  def acknowledge_can(self, sequence: int):
    if type(sequence) is not int or not 0 < sequence <= self.can_sequence:
      return
    while self.can_pending and self.can_pending[0][0] <= sequence:
      self.can_pending_bytes -= self.can_pending.popleft()[1]

  def update(self):
    if self.raw:
      self.update_raw()
      return

    if self.can_sock is not None:
      # Acknowledgments bound the queue even when the browser stops rendering.
      # libdatachannel-py buffered_amount() crashes on the pinned native binding.
      for _ in range(256):
        if self.can_pending_bytes > 1024 * 1024:
          for channel in self.channels:
            if channel.is_open():
              channel.close()
          self._enabled = False
          return
        event = messaging.recv_one_or_none(self.can_sock)
        if event is None:
          break
        self.can_sequence += 1
        encoded = json.dumps({
          "type": "can", "sequence": self.can_sequence, "logMonoTime": str(event.logMonoTime),
          "valid": event.valid, "encoding": "base64",
          "data": [{"address": m.address, "src": m.src, "dat": base64.b64encode(m.dat).decode("ascii")} for m in event.can],
        }, separators=(",", ":")).encode()
        self.can_pending.append((self.can_sequence, len(encoded)))
        self.can_pending_bytes += len(encoded)
        for channel in self.channels:
          if channel.is_open():
            channel.send(encoded)

    self.sm.update(0)
    for service, updated in self.sm.updated.items():
      if not updated:
        continue
      # Cabana needs the fingerprint, not binary firmware records or vehicle identity.
      msg_dict = {"carFingerprint": self.sm[service].carFingerprint} if service == "carParams" else self.to_json(self.sm[service])
      mono_time, valid = self.sm.logMonoTime[service], self.sm.valid[service]
      outgoing_msg = {"type": service, "logMonoTime": mono_time, "valid": valid, "data": msg_dict}
      encoded_msg = json.dumps(outgoing_msg, separators=(",", ":")).encode()
      for channel in self.channels:
        if channel.is_open():
          channel.send(encoded_msg)
