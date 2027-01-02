#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <thread>
#include <vector>

#include "system/loggerd/encoder/encoder.h"

class VamosEncoder : public VideoEncoder {
public:
  VamosEncoder(const EncoderInfo &encoder_info, int in_width, int in_height);
  ~VamosEncoder();

  void register_buffers(const VisionBuf *bufs, size_t count);
  int encode_frame(VisionBuf *buf, VisionIpcBufExtra *extra) override;
  void encoder_open() override;
  void encoder_close() override;
  void set_bitrate(int bitrate) override;
  void request_keyframe() override;

private:
  bool connect_and_open();
  void reader_loop();
  void teardown();

  int sock_fd = -1;
  int ring_fd = -1;
  uint8_t *ring_addr = nullptr;
  size_t ring_size = 0;

  bool session_ready = false;
  bool is_open = false;
  int segment_num = -1;
  int counter = 0;
  int current_bitrate = -1;
  bool constant_bitrate = false;
  bool hevc = false;

  uint32_t buf_stride = 0;
  uint32_t buf_uv_offset = 0;
  uint32_t buf_len = 0;
  std::vector<int> registered_fds;

  std::mutex write_lock;
  std::mutex flush_lock;
  std::condition_variable flush_cv;
  bool flush_done = false;
  std::atomic<bool> stop_reader = false;
  std::thread reader_thread;
};
