#pragma once
// Shared Unix-socket framing helpers for VamOS binary hardware daemons
// (mcud, lightd, camd, encd). Header-only so each binary links zero extra objects.

#include <sys/socket.h>
#include <sys/time.h>
#include <sys/uio.h>
#include <sys/un.h>
#include <unistd.h>

#include <cerrno>
#include <cstdint>
#include <cstring>
#include <vector>

namespace vamos_ipc {

struct __attribute__((packed)) FrameHdr {
  uint32_t len;
  uint16_t opcode;
  uint16_t flags;
};
static_assert(sizeof(FrameHdr) == 8);

inline int connect_unix(const char *path, int timeout_ms = 0) {
  int fd = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
  if (fd < 0) return -1;
  if (timeout_ms > 0) {
    struct timeval tv = {timeout_ms / 1000, (timeout_ms % 1000) * 1000};
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
  }
  struct sockaddr_un addr = {};
  addr.sun_family = AF_UNIX;
  strncpy(addr.sun_path, path, sizeof(addr.sun_path) - 1);
  if (connect(fd, reinterpret_cast<struct sockaddr *>(&addr), sizeof(addr)) != 0) {
    close(fd);
    return -1;
  }
  return fd;
}

inline bool send_iov_all(int fd, struct iovec *iov, int iovcnt) {
  int idx = 0;
  while (idx < iovcnt) {
    if (iov[idx].iov_len == 0) {
      ++idx;
      continue;
    }
    struct msghdr msg = {};
    msg.msg_iov = &iov[idx];
    msg.msg_iovlen = static_cast<size_t>(iovcnt - idx);
    ssize_t n = sendmsg(fd, &msg, MSG_NOSIGNAL);
    if (n > 0) {
      size_t rem = static_cast<size_t>(n);
      while (idx < iovcnt && rem >= iov[idx].iov_len) {
        rem -= iov[idx].iov_len;
        ++idx;
      }
      if (idx < iovcnt && rem > 0) {
        iov[idx].iov_base = static_cast<uint8_t *>(iov[idx].iov_base) + rem;
        iov[idx].iov_len -= rem;
      }
    } else if (n < 0 && errno == EINTR) {
      continue;
    } else {
      return false;
    }
  }
  return true;
}

inline bool send_frame(int fd, uint16_t op, const void *payload = nullptr, size_t len = 0, uint16_t flags = 0) {
  FrameHdr hdr = {static_cast<uint32_t>(len), op, flags};
  struct iovec iov[2] = {{&hdr, sizeof(hdr)}, {const_cast<void *>(payload), len}};
  return send_iov_all(fd, iov, len > 0 ? 2 : 1);
}

inline bool send_frame_with_fds(int fd, uint16_t op, const void *payload, size_t len, const std::vector<int> &fds) {
  FrameHdr hdr = {static_cast<uint32_t>(len), op, 0};
  struct iovec iov[2] = {{&hdr, sizeof(hdr)}, {const_cast<void *>(payload), len}};
  struct msghdr m = {};
  m.msg_iov = iov;
  m.msg_iovlen = len > 0 ? 2 : 1;
  std::vector<char> cmsg_buf;
  if (!fds.empty()) {
    size_t fd_bytes = fds.size() * sizeof(int);
    cmsg_buf.resize(CMSG_SPACE(fd_bytes));
    m.msg_control = cmsg_buf.data();
    m.msg_controllen = cmsg_buf.size();
    struct cmsghdr *cmsg = CMSG_FIRSTHDR(&m);
    cmsg->cmsg_level = SOL_SOCKET;
    cmsg->cmsg_type = SCM_RIGHTS;
    cmsg->cmsg_len = CMSG_LEN(fd_bytes);
    memcpy(CMSG_DATA(cmsg), fds.data(), fd_bytes);
  }
  const ssize_t total = static_cast<ssize_t>(sizeof(hdr) + len);
  while (true) {
    ssize_t n = sendmsg(fd, &m, MSG_NOSIGNAL);
    if (n == total) return true;
    if (n < 0 && errno == EINTR) continue;
    return false;
  }
}

inline bool recv_exact(int fd, void *buf, size_t len) {
  uint8_t *p = static_cast<uint8_t *>(buf);
  for (size_t off = 0; off < len;) {
    ssize_t n = recv(fd, p + off, len - off, 0);
    if (n > 0) {
      off += static_cast<size_t>(n);
    } else if (n < 0 && errno == EINTR) {
      continue;
    } else {
      return false;
    }
  }
  return true;
}

inline bool recv_exact_with_fds(int fd, void *buf, size_t len, std::vector<int> &fds_out) {
  uint8_t *p = static_cast<uint8_t *>(buf);
  char cmsg_buf[CMSG_SPACE(sizeof(int) * 32)];
  for (size_t off = 0; off < len;) {
    struct iovec iov = {p + off, len - off};
    struct msghdr msg = {};
    msg.msg_iov = &iov;
    msg.msg_iovlen = 1;
    msg.msg_control = cmsg_buf;
    msg.msg_controllen = sizeof(cmsg_buf);
    ssize_t n = recvmsg(fd, &msg, MSG_CMSG_CLOEXEC);
    if (n == 0) return false;
    if (n < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    for (struct cmsghdr *cmsg = CMSG_FIRSTHDR(&msg); cmsg != nullptr; cmsg = CMSG_NXTHDR(&msg, cmsg)) {
      if (cmsg->cmsg_level == SOL_SOCKET && cmsg->cmsg_type == SCM_RIGHTS) {
        size_t count = (cmsg->cmsg_len - CMSG_LEN(0)) / sizeof(int);
        const int *rfds = reinterpret_cast<const int *>(CMSG_DATA(cmsg));
        fds_out.insert(fds_out.end(), rfds, rfds + count);
      }
    }
    off += static_cast<size_t>(n);
  }
  return true;
}

}  // namespace vamos_ipc
