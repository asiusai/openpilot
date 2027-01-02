#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <thread>
#include <vector>

#include "system/loggerd/encoder/encoder.h"

class VenusEncoder : public VideoEncoder {
public:
  VenusEncoder(const EncoderInfo &encoder_info, int in_width, int in_height);
  ~VenusEncoder();

  int encode_frame(VisionBuf *buf, VisionIpcBufExtra *extra) override;
  void encoder_open() override;
  void encoder_close() override;
  void set_bitrate(int bitrate) override;
  void request_keyframe() override;

private:
  struct CaptureBuffer {
    void *addr = nullptr;
    size_t len = 0;
  };

  struct InputSlot {
    InputSlot() { staging.fd = -1; }
    bool has_staging() const { return staging.addr != nullptr && staging.fd >= 0; }

    bool in_use = false;
    int bound_fd = -1;
    uint64_t last_released = 0;
    VisionBuf staging;
  };

  bool initialize();
  void cleanup();
  void dequeue_handler();
  void wake_dequeue();
  bool queue_capture_buffer(unsigned int index);
  bool set_control(uint32_t id, int32_t value, bool required = true);
  bool can_direct_import(const VisionBuf *buf) const;
  bool acquire_input_slot(int preferred_fd, bool prefer_staging, unsigned int &index);
  void release_input_slot(unsigned int index);
  bool copy_input(VisionBuf *source, VisionBuf &destination) const;

  int fd = -1;
  int wakeup_fd = -1;
  bool valid = false;
  bool is_open = false;
  bool capture_streaming = false;
  bool output_streaming = false;
  int segment_num = -1;
  int counter = 0;
  bool hevc = false;
  bool constant_bitrate = false;
  int current_bitrate = -1;
  unsigned int input_size = 0;
  unsigned int input_stride = 0;
  unsigned int input_uv_offset = 0;

  std::atomic<bool> stop_dequeue = false;
  std::atomic<unsigned int> outstanding = 0;
  std::atomic<unsigned int> in_flight_inputs = 0;
  std::thread dequeue_thread;
  std::mutex extras_lock;
  std::condition_variable extras_cv;
  std::deque<VisionIpcBufExtra> extras;
  std::mutex input_lock;
  std::condition_variable input_cv;
  std::atomic<unsigned int> input_waiters = 0;
  uint64_t release_seq = 0;
  std::vector<CaptureBuffer> capture_buffers;
  std::vector<InputSlot> input_slots;
  std::vector<capnp::byte> codec_header;
  std::vector<capnp::byte> aligned_payload;
};
