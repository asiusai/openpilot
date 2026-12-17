#pragma once

#include <atomic>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <thread>
#include <vector>

#include "common/queue.h"
#include "system/loggerd/encoder/encoder.h"

class VenusEncoder : public VideoEncoder {
public:
  VenusEncoder(const EncoderInfo &encoder_info, int in_width, int in_height);
  ~VenusEncoder();

  int encode_frame(VisionBuf *buf, VisionIpcBufExtra *extra) override;
  void encoder_open() override;
  void encoder_close() override;
  // Bitrate and keyframes are fixed at startup: runtime changes can crash Dragon's Venus firmware.
  // WebRTC uses the periodic IDR frames.
  void set_bitrate(int) override {}
  void request_keyframe() override {}

private:
  struct CaptureBuffer {
    void *addr = nullptr;
    size_t len = 0;
  };

  bool initialize();
  void cleanup();
  void dequeue_handler();
  bool queue_capture_buffer(unsigned int index);
  bool set_control(uint32_t id, int32_t value, bool required = true);
  bool copy_input(VisionBuf *source, VisionBuf &destination) const;

  int fd = -1;
  bool valid = false;
  bool is_open = false;
  bool capture_streaming = false;
  bool output_streaming = false;
  int segment_num = -1;
  int counter = 0;
  bool hevc = false;
  unsigned int input_size = 0;
  unsigned int input_stride = 0;
  unsigned int input_uv_offset = 0;

  std::atomic<bool> stop_dequeue = false;
  std::atomic<unsigned int> outstanding = 0;
  std::thread dequeue_thread;
  std::mutex extras_lock;
  std::condition_variable extras_cv;
  std::deque<VisionIpcBufExtra> extras;
  SafeQueue<unsigned int> free_input_buffers;
  std::vector<CaptureBuffer> capture_buffers;
  std::vector<VisionBuf> input_buffers;
  std::vector<capnp::byte> codec_header;
};
