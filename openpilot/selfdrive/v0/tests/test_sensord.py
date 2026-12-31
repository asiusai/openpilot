import threading
import unittest
from unittest.mock import patch

from openpilot.selfdrive.v0 import sensord


class TestSensordThreadFailure(unittest.TestCase):
  def test_gpio_event_fd_closes_when_irq_setup_fails(self):
    stop = threading.Event()
    with patch.object(sensord.messaging, "PubMaster"), \
         patch.object(sensord, "gpio_event_fd", return_value=123), \
         patch.object(sensord, "get_irqs_for_action", side_effect=RuntimeError("irq setup failed")), \
         patch.object(sensord.os, "close") as close:
      with self.assertRaisesRegex(RuntimeError, "irq setup failed"):
        sensord.interrupt_loop([], stop)
    close.assert_called_once_with(123)

  def test_worker_failure_signals_main_thread_to_exit(self):
    stop = threading.Event()
    errors: list[BaseException] = []

    def broken_worker() -> None:
      raise RuntimeError("sensor failed")

    with patch.object(sensord.cloudlog, "exception"):
      sensord._run_sensor_thread(broken_worker, (), stop, errors)

    self.assertTrue(stop.is_set())
    self.assertIsInstance(errors[0], RuntimeError)


if __name__ == "__main__":
  unittest.main()
