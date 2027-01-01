import unittest
from unittest import mock

from openpilot.system.ubloxd import m10d


class _TrickleResponse:
  status_code = 200

  def __init__(self):
    self.closed = False

  def __enter__(self):
    return self

  def __exit__(self, *_args):
    self.closed = True

  def iter_content(self, chunk_size):
    assert chunk_size == 512
    yield b"x"


class TestM10OrbitDeadline(unittest.TestCase):
  def test_orbit_download_enforces_total_deadline_and_closes_response(self):
    response = _TrickleResponse()
    with mock.patch("requests.get", return_value=response), \
         mock.patch.object(m10d, "api_origin", return_value="https://api.example"), \
         mock.patch.object(m10d.time, "monotonic", side_effect=[10.0, 10.0 + m10d.ORBITS_FETCH_DEADLINE]):
      with self.assertRaisesRegex(TimeoutError, "total deadline"):
        m10d.download_orbits()

    self.assertTrue(response.closed)
