import asyncio
from collections.abc import Callable
import os
import time
from typing import Any

from openpilot.common.params import Params


def _build_bitrates(high_bitrate: int) -> list[int]:
  base = [b for b in (500_000, 1_500_000, 3_000_000) if b < high_bitrate]
  return [*base, high_bitrate]


class LivestreamBitrateController:
  bitrates = _build_bitrates(int(os.environ.get("STREAM_BITRATE", "5000000")))
  label_to_bitrate = {
    "high": bitrates[-1],
    "med": min(1_500_000, bitrates[-1]),
    "low": bitrates[0],
  }
  sample_interval = 0.2
  # RTCP Receiver Reports arrive roughly once per second, and _sample() ignores
  # unchanged reports, so sample counts measure new RTCP report intervals.
  severe_level = 0.25  # drop 2 tiers immediately
  high_level = 0.08    # drop 1 tier immediately
  med_level = 0.03     # drop after down_samples consecutive reports
  low_level = 0.005    # raise after up_samples clean reports (<= 1/256 lost)
  down_samples = 2
  initial_up_samples = 3
  max_up_samples = 24
  min_up_report_interval = 0.8  # ignore sub-second compound RTCP (PLI/NACK) bursts when ramping up
  param_name = "LivestreamEncoderBitrate"

  def __init__(self, get_stats: Callable[[], dict[str, Any]], params: Params, enabled: bool = True,
               clock: Callable[[], float] = time.monotonic):
    self.get_stats = get_stats
    self.params = params
    self._clock = clock

    # Start at medium (1.5 Mbps) so Live connects cleanly without saturating 2.4 GHz Wi-Fi,
    # then ramp up once clean RTCP Receiver Reports arrive.
    self.level = 1 if len(self.bitrates) > 1 else 0
    self._publish(self.bitrates[self.level])
    self.prev_stats: dict[str, tuple[Any, ...]] = {}
    self.down_counter = 0
    self.up_counter = 0
    self.up_samples = self.initial_up_samples
    self._last_up_sample_t = self._clock()
    self._auto = True
    self._enabled = enabled

  def enable(self, enable: bool):
    self._enabled = enable

  async def run(self):
    while True:
      await asyncio.sleep(self.sample_interval)
      if not self._enabled or not self._auto:
        continue

      loss_rate = self._sample()
      if loss_rate is None:
        continue
      self._update(loss_rate)

  def _update(self, loss_rate: float) -> None:
    if loss_rate >= self.high_level:
      self.up_counter = 0
      self.down_counter = 0
      if self.level > 0:
        step = 2 if loss_rate >= self.severe_level else 1
        self.level = max(0, self.level - step)
        self.up_samples = min(self.max_up_samples, self.up_samples * 2)
        self._publish(self.bitrates[self.level])
    elif loss_rate >= self.med_level:
      self.up_counter = 0
      if self.level > 0:
        self.down_counter += 1
        if self.down_counter >= self.down_samples:
          self.level -= 1
          self.up_samples = min(self.max_up_samples, self.up_samples * 2)
          self.down_counter = 0
          self._publish(self.bitrates[self.level])
    elif loss_rate <= self.low_level:
      self.down_counter = 0
      now = self._clock()
      if now - self._last_up_sample_t < self.min_up_report_interval:
        return
      self._last_up_sample_t = now
      self.up_counter += 1
      if self.up_counter >= self.up_samples:
        self.up_counter = 0
        if self.level < len(self.bitrates) - 1:
          self.level += 1
          self._publish(self.bitrates[self.level])
        else:
          self.up_samples = max(self.initial_up_samples, self.up_samples // 2)
    else:
      self.down_counter = 0
      self.up_counter = 0

  def _sample(self) -> float | None:
    stats = self.get_stats()
    if not stats:
      return None

    worst_loss: float | None = None
    for track_id, report in stats.items():
      current = (report.ssrc, report.fraction_lost, report.packets_lost, report.highest_seq_no, report.jitter, report.lsr, report.dlsr)
      if self.prev_stats.get(track_id) == current:
        continue
      self.prev_stats[track_id] = current
      loss = report.fraction_lost / 256
      if worst_loss is None or loss > worst_loss:
        worst_loss = loss
    return worst_loss

  def _publish(self, bitrate: int):
    self.params.put(self.param_name, int(bitrate))

  def set_quality(self, quality):
    if quality in self.label_to_bitrate:
      target = self.label_to_bitrate[quality]
      if target in self.bitrates:
        self.level = self.bitrates.index(target)
      self.down_counter = 0
      self.up_counter = 0
      self._publish(target)
      self._auto = False
    elif quality == "auto":
      self._auto = True
      self.down_counter = 0
      self.up_counter = 0
      self.up_samples = self.initial_up_samples
      self._last_up_sample_t = self._clock()
