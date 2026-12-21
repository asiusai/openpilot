#include <cassert>
#include <cerrno>
#include <climits>
#include <cstdlib>
#include <mutex>
#ifdef __COMMA_HARDWARE__
#include <exception>
#include <stdexcept>
#endif

#ifdef __COMMA_HARDWARE__
#include "system/loggerd/clip_encoder.h"
#endif
#include "system/loggerd/loggerd.h"
#include "system/loggerd/encoder/jpeg_encoder.h"

#ifdef __COMMA_HARDWARE__
#include "system/loggerd/encoder/v4l_encoder.h"
#define Encoder V4LEncoder
#elif defined(__ASIUS_HARDWARE__)
#include "system/loggerd/encoder/venus_encoder.h"
#define Encoder VenusEncoder
#else
#include "system/loggerd/encoder/ffmpeg_encoder.h"
#define Encoder FfmpegEncoder
#endif

ExitHandler do_exit;

struct EncoderdState {
  int max_waiting = 0;

  // Sync logic for startup
  std::atomic<int> encoders_ready = 0;
  std::atomic<uint32_t> start_frame_id = 0;
  bool camera_ready[VISION_STREAM_WIDE_ROAD + 1] = {};
  bool camera_synced[VISION_STREAM_WIDE_ROAD + 1] = {};

  // Live stream parameter state shared across live camera threads
  std::mutex live_params_lock;
  Params live_params;
  uint64_t live_bitrate_poll_ns = 0;
  uint64_t live_keyframe_poll_ns = 0;
  int live_bitrate = 0;
  uint64_t live_keyframe_gen = 0;
};

// Handle initial encoder syncing by waiting for all encoders to reach the same frame id
bool sync_encoders(EncoderdState *s, VisionStreamType cam_type, uint32_t frame_id) {
  if (s->camera_synced[cam_type]) return true;

  if (s->max_waiting > 1 && s->encoders_ready != s->max_waiting) {
    // add a small margin to the start frame id in case one of the encoders already dropped the next frame
    update_max_atomic(s->start_frame_id, frame_id + 2);
    if (std::exchange(s->camera_ready[cam_type], true) == false) {
      ++s->encoders_ready;
      LOGD("camera %d encoder ready", cam_type);
    }
    return false;
  } else {
    if (s->max_waiting == 1) update_max_atomic(s->start_frame_id, frame_id);
    bool synced = frame_id >= s->start_frame_id;
    s->camera_synced[cam_type] = synced;
    if (!synced) LOGD("camera %d waiting for frame %d, cur %d", cam_type, (int)s->start_frame_id, frame_id);
    return synced;
  }
}

struct LiveControlState {
  int bitrate = 0;
  uint64_t keyframe_gen = 0;
};

LiveControlState poll_live_controls(EncoderdState *s) {
  std::scoped_lock lk(s->live_params_lock);
  const uint64_t now = nanos_since_boot();
  constexpr uint64_t kKeyframePollNs = 20ULL * 1000 * 1000;  // 20 ms
  constexpr uint64_t kBitratePollNs = 100ULL * 1000 * 1000;  // 100 ms

  if (s->live_bitrate_poll_ns == 0 || now - s->live_bitrate_poll_ns >= kBitratePollNs) {
    s->live_bitrate_poll_ns = now;
    std::string val = s->live_params.get("LivestreamEncoderBitrate");
    if (!val.empty()) {
      char *end = nullptr;
      errno = 0;
      long parsed = std::strtol(val.c_str(), &end, 10);
      if (errno == 0 && end != val.c_str() && *end == '\0' && parsed > 0 && parsed <= INT_MAX) {
        s->live_bitrate = static_cast<int>(parsed);
      } else {
        LOGE("invalid LivestreamEncoderBitrate value '%s'", val.c_str());
      }
    }
  }

  if (s->live_keyframe_poll_ns == 0 || now - s->live_keyframe_poll_ns >= kKeyframePollNs) {
    s->live_keyframe_poll_ns = now;
    if (s->live_params.getBool("LivestreamRequestKeyframe")) {
      s->live_params.putBool("LivestreamRequestKeyframe", false);
      ++s->live_keyframe_gen;
    }
  }

  return {s->live_bitrate, s->live_keyframe_gen};
}

void encoder_thread(EncoderdState *s, const LogCameraInfo &cam_info) {
  util::set_thread_name(cam_info.thread_name);

  std::vector<std::unique_ptr<Encoder>> encoders;

  VisionIpcClient vipc_client = VisionIpcClient("camerad", cam_info.stream_type, false);

  std::unique_ptr<JpegEncoder> jpeg_encoder;

  const bool live = std::all_of(cam_info.encoder_infos.begin(), cam_info.encoder_infos.end(), [](auto &e) { return e.is_live; });

  int cur_seg = 0;
  int applied_bitrate = 0;
  uint64_t applied_keyframe_gen = 0;
  while (!do_exit) {
    if (!vipc_client.connect(false)) {
      util::sleep_for(5);
      continue;
    }

    // init encoders
    if (encoders.empty()) {
      const VisionBuf &buf_info = vipc_client.buffers[0];
      LOGW("encoder %s init %zux%zu", cam_info.thread_name, buf_info.width, buf_info.height);
      assert(buf_info.width > 0 && buf_info.height > 0);

      for (const auto &encoder_info : cam_info.encoder_infos) {
        auto &e = encoders.emplace_back(new Encoder(encoder_info, buf_info.width, buf_info.height));
        e->encoder_open();
      }

      // Only one thumbnail can be generated per camera stream
      if (auto thumbnail_name = cam_info.encoder_infos[0].thumbnail_name) {
        jpeg_encoder = std::make_unique<JpegEncoder>(thumbnail_name, buf_info.width / 4, buf_info.height / 4);
      }
    }

    bool lagging = false;
    bool subscribed = false;
    int frames_waited = 0;
#ifdef __ASIUS_HARDWARE__
    uint64_t last_frame_ns = nanos_since_boot();
#endif
    while (!do_exit) {
      VisionIpcBufExtra extra;
      VisionBuf* buf = vipc_client.recv(&extra);
#ifdef __ASIUS_HARDWARE__
      if (buf == nullptr) {
        constexpr uint64_t reconnect_timeout_ns = 2ULL * 1000 * 1000 * 1000;
        if (!vipc_client.is_connected() || nanos_since_boot() - last_frame_ns >= reconnect_timeout_ns) {
          LOGW("encoder %s reconnecting after camera frame timeout", cam_info.thread_name);
          break;
        }
        continue;
      }
      last_frame_ns = nanos_since_boot();
#else
      if (buf == nullptr) continue;
#endif

      // detect loop around and drop the frames
      if (buf->get_frame_id() != extra.frame_id) {
        if (!lagging) {
          LOGE("encoder %s lag  buffer id: %" PRIu64 " extra id: %d", cam_info.thread_name, buf->get_frame_id(), extra.frame_id);
          lagging = true;
        }
        continue;
      }
      lagging = false;

      // creating our publishers kicked out any subscriber that was already connected (loggerd), and they lose
      // everything we send until they reconnect, like the first keyframe. so wait for them, but not forever
      if (!live && !subscribed) {
        subscribed = std::all_of(encoders.begin(), encoders.end(), [](auto &e) { return e->subscribed(); }) || ++frames_waited > MAIN_FPS * 2;
        if (!subscribed) continue;
      }

      if (!live && !sync_encoders(s, cam_info.stream_type, extra.frame_id)) {
        continue;
      }
      if (do_exit) break;

      // do rotation if required
      const int frames_per_seg = SEGMENT_LENGTH * MAIN_FPS;
      if (!live && extra.frame_id >= ((cur_seg + 1) * frames_per_seg) + s->start_frame_id) {
        for (auto &e : encoders) {
          e->encoder_close();
          e->encoder_open();
        }
        ++cur_seg;
      }

      LiveControlState live_ctrl;
      if (live) {
        live_ctrl = poll_live_controls(s);
      }

      // encode a frame
      for (int i = 0; i < encoders.size(); ++i) {
        if (cam_info.encoder_infos[i].is_live) {
          if (live_ctrl.bitrate > 0 && live_ctrl.bitrate != applied_bitrate) {
            encoders[i]->set_bitrate(live_ctrl.bitrate);
          }
          if (live_ctrl.keyframe_gen != applied_keyframe_gen) {
            encoders[i]->request_keyframe();
          }
        }

        int out_id = encoders[i]->encode_frame(buf, &extra);

        if (out_id == -1) {
          LOGE("Failed to encode frame. frame_id: %d", extra.frame_id);
        }
      }
      if (live) {
        if (live_ctrl.bitrate > 0) applied_bitrate = live_ctrl.bitrate;
        applied_keyframe_gen = live_ctrl.keyframe_gen;
      }

      if (jpeg_encoder && (extra.frame_id % 1200 == 100)) {
        jpeg_encoder->pushThumbnail(buf, extra);
      }
    }
  }
}

template <size_t N>
void encoderd_thread(const LogCameraInfo (&cameras)[N]) {
  EncoderdState s;

  std::set<VisionStreamType> streams;
  while (!do_exit) {
    streams = VisionIpcClient::getAvailableStreams("camerad", false);
    if (!streams.empty()) {
      break;
    }
    util::sleep_for(100);
  }

  if (!streams.empty()) {
    std::vector<std::thread> encoder_threads;
    for (auto stream : streams) {
      auto it = std::find_if(std::begin(cameras), std::end(cameras),
                             [stream](auto &cam) { return cam.stream_type == stream; });
      assert(it != std::end(cameras));
      ++s.max_waiting;
      encoder_threads.push_back(std::thread(encoder_thread, &s, *it));
    }

    for (auto &t : encoder_threads) t.join();
  }
}

int main(int argc, char* argv[]) {
#ifdef __COMMA_HARDWARE__
  if (argc > 1 && std::string(argv[1]) == "--clip") {
    if (argc < 6) {
      fprintf(stderr, "usage: encoderd --clip OUTPUT START DURATION [--bitrate BPS] [--speedup N] "
                      "[--metadata JSON] SEGMENT [SEGMENT ...]\n");
      return 2;
    }
    try {
      int bitrate = 5'000'000;
      int speedup = 1;
      std::string metadata;
      int input_arg = 5;
      while (input_arg < argc && std::string(argv[input_arg]).rfind("--", 0) == 0) {
        const std::string option = argv[input_arg++];
        if (option == "--") break;
        if (input_arg == argc) throw std::invalid_argument("missing clip option value");
        if (option == "--bitrate") bitrate = std::stoi(argv[input_arg++]);
        else if (option == "--speedup") speedup = std::stoi(argv[input_arg++]);
        else if (option == "--metadata") metadata = argv[input_arg++];
        else throw std::invalid_argument("unknown clip option: " + option);
      }
      if (input_arg == argc) throw std::invalid_argument("missing clip input");
      std::vector<std::string> inputs(argv + input_arg, argv + argc);
      return encode_clip(inputs, argv[2], std::stod(argv[3]), std::stod(argv[4]),
                         bitrate, speedup, metadata);
    } catch (const std::exception &e) {
      fprintf(stderr, "clip encoding failed: %s\n", e.what());
      return 1;
    }
  }
#endif
  if (!Hardware::PC()) {
    int ret;
    ret = util::set_realtime_priority(52);
    assert(ret == 0);
#ifdef __ASIUS_HARDWARE__
    // Avoid SPI/pandad on core 3 and controls/cameras/models on cores 4/6/7.
    // Core 5 provides onroad capacity; core 2 stays online during offroad power save.
    ret = util::set_core_affinity({2, 5});
#else
    ret = util::set_core_affinity({3});
#endif
    assert(ret == 0);
  }
  if (argc > 1) {
    std::string arg1(argv[1]);
    if (arg1 == "--stream") {
      encoderd_thread(stream_cameras_logged);
    } else {
      LOGE("Argument '%s' is not supported", arg1.c_str());
    }
  } else {
    encoderd_thread(cameras_logged);
  }
  return 0;
}
