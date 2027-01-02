#include "system/loggerd/storage_uploader/http_client.h"

#include <dlfcn.h>

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <stdexcept>

namespace storage {

namespace {

constexpr long kCurlGlobalDefault = 3;
constexpr int kCurlOptWriteData = 10001;
constexpr int kCurlOptUrl = 10002;
constexpr int kCurlOptReadData = 10009;
constexpr int kCurlOptWriteFunction = 20011;
constexpr int kCurlOptReadFunction = 20012;
constexpr int kCurlOptTimeout = 13;
constexpr int kCurlOptPostFields = 10015;
constexpr int kCurlOptHttpHeader = 10023;
constexpr int kCurlOptCustomRequest = 10036;
constexpr int kCurlOptUpload = 46;
constexpr int kCurlOptFollowLocation = 52;
constexpr int kCurlOptNoSignal = 99;
constexpr int kCurlOptInfileSizeLarge = 30115;
constexpr int kCurlOptPostFieldSizeLarge = 30120;
constexpr int kCurlInfoResponseCode = 0x200002;
constexpr size_t kCurlReadFuncAbort = 0x10000000;

struct curl_slist;

struct LibCurl {
  void *handle = nullptr;
  int (*curl_global_init)(long) = nullptr;
  void *(*curl_easy_init)() = nullptr;
  void (*curl_easy_reset)(void *) = nullptr;
  int (*curl_easy_setopt)(void *, int, ...) = nullptr;
  int (*curl_easy_perform)(void *) = nullptr;
  int (*curl_easy_getinfo)(void *, int, ...) = nullptr;
  void (*curl_easy_cleanup)(void *) = nullptr;
  curl_slist *(*curl_slist_append)(curl_slist *, const char *) = nullptr;
  void (*curl_slist_free_all)(curl_slist *) = nullptr;
  const char *(*curl_easy_strerror)(int) = nullptr;

  template <typename T>
  void load(T &fn, const char *name) {
    fn = reinterpret_cast<T>(dlsym(handle, name));
    if (!fn) throw std::runtime_error(std::string("libcurl missing symbol: ") + name);
  }
};

const LibCurl &curl_api() {
  static LibCurl api;
  static std::once_flag once;
  std::call_once(once, []() {
#if defined(__APPLE__)
    const char *candidates[] = {"libcurl.4.dylib", "libcurl.dylib"};
#else
    const char *candidates[] = {"libcurl.so.4", "libcurl.so"};
#endif
    for (const char *name : candidates) {
      api.handle = dlopen(name, RTLD_NOW | RTLD_LOCAL);
      if (api.handle) break;
    }
    if (!api.handle) throw std::runtime_error("failed to load libcurl.so.4");
    api.load(api.curl_global_init, "curl_global_init");
    api.load(api.curl_easy_init, "curl_easy_init");
    api.load(api.curl_easy_reset, "curl_easy_reset");
    api.load(api.curl_easy_setopt, "curl_easy_setopt");
    api.load(api.curl_easy_perform, "curl_easy_perform");
    api.load(api.curl_easy_getinfo, "curl_easy_getinfo");
    api.load(api.curl_easy_cleanup, "curl_easy_cleanup");
    api.load(api.curl_slist_append, "curl_slist_append");
    api.load(api.curl_slist_free_all, "curl_slist_free_all");
    api.load(api.curl_easy_strerror, "curl_easy_strerror");
    api.curl_global_init(kCurlGlobalDefault);
  });
  return api;
}

size_t write_to_string(char *ptr, size_t size, size_t nmemb, void *userdata) {
  auto *out = static_cast<std::string *>(userdata);
  size_t total = size * nmemb;
  // Cap response body to 16 MiB so a hostile server cannot OOM the uploader.
  if (out->size() + total > 16u * 1024u * 1024u) return 0;
  out->append(ptr, total);
  return total;
}

struct ReadCtx {
  std::function<size_t(char *, size_t)> cb;
};

size_t read_from_cb(char *ptr, size_t size, size_t nmemb, void *userdata) {
  auto *ctx = static_cast<ReadCtx *>(userdata);
  size_t n = ctx->cb(ptr, size * nmemb);
  if (n == static_cast<size_t>(-1)) return kCurlReadFuncAbort;
  return n;
}

}  // namespace

bool parse_url(const std::string &url, UrlParts &out) {
  out = {};
  size_t pos = url.find("://");
  if (pos == std::string::npos || pos == 0) return false;
  out.scheme = url.substr(0, pos);
  for (char &c : out.scheme) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));

  size_t auth_start = pos + 3;
  size_t path_start = url.find_first_of("/?#", auth_start);
  std::string auth = (path_start == std::string::npos) ? url.substr(auth_start) : url.substr(auth_start, path_start - auth_start);
  if (auth.empty()) return false;
  if (auth.find('@') != std::string::npos) {
    out.has_userinfo = true;
    return false;
  }
  out.netloc = auth;
  if (auth[0] == '[') {
    size_t close = auth.find(']');
    if (close == std::string::npos) return false;
    out.host = auth.substr(1, close - 1);
    if (close + 1 < auth.size()) {
      if (auth[close + 1] != ':') return false;
      std::string ps = auth.substr(close + 2);
      if (ps.empty()) return false;
      for (char c : ps) if (!std::isdigit(static_cast<unsigned char>(c))) return false;
      long p = std::strtol(ps.c_str(), nullptr, 10);
      if (p < 0 || p > 65535) return false;
      out.port = static_cast<int>(p);
    }
  } else {
    size_t colon = auth.rfind(':');
    if (colon != std::string::npos) {
      out.host = auth.substr(0, colon);
      std::string ps = auth.substr(colon + 1);
      if (ps.empty()) return false;
      for (char c : ps) if (!std::isdigit(static_cast<unsigned char>(c))) return false;
      long p = std::strtol(ps.c_str(), nullptr, 10);
      if (p < 0 || p > 65535) return false;
      out.port = static_cast<int>(p);
    } else {
      out.host = auth;
    }
  }
  if (out.host.empty()) return false;
  if (path_start == std::string::npos) {
    out.path_and_query = "/";
  } else {
    std::string rest = url.substr(path_start);
    size_t frag = rest.find('#');
    if (frag != std::string::npos) rest.resize(frag);
    if (rest.empty() || rest[0] == '?') rest = "/" + rest;
    out.path_and_query = rest;
  }
  return true;
}

std::string validate_service_host(const std::string &raw, const std::string &scheme) {
  size_t a = 0;
  while (a < raw.size() && std::isspace(static_cast<unsigned char>(raw[a]))) ++a;
  size_t b = raw.size();
  while (b > a && std::isspace(static_cast<unsigned char>(raw[b - 1]))) --b;
  std::string text = raw.substr(a, b - a);
  if (text.empty()) return "";
  for (char c : text) {
    if (std::isspace(static_cast<unsigned char>(c)) || c == '\\' || c == '?' || c == '#') {
      throw std::runtime_error("Use a secure service URL without a path or credentials");
    }
  }
  UrlParts parts;
  if (!parse_url(text, parts) || parts.scheme != scheme || parts.host.empty() || parts.has_userinfo ||
      (parts.path_and_query != "/" && !parts.path_and_query.empty())) {
    throw std::runtime_error("Use a secure service URL without a path or credentials");
  }
  while (!text.empty() && text.back() == '/') text.pop_back();
  return text;
}

std::string url_encode_query_value(const std::string &value) {
  std::string out;
  out.reserve(value.size());
  for (unsigned char c : value) {
    if (std::isalnum(c) || c == '-' || c == '_' || c == '.' || c == '~') {
      out.push_back(static_cast<char>(c));
    } else {
      char buf[4];
      std::snprintf(buf, sizeof(buf), "%%%02X", static_cast<unsigned>(c));
      out += buf;
    }
  }
  return out;
}

HttpClient::HttpClient() {
  curl_ = curl_api().curl_easy_init();
  if (!curl_) throw std::runtime_error("curl_easy_init failed");
}

HttpClient::~HttpClient() {
  if (curl_) curl_api().curl_easy_cleanup(curl_);
}

HttpResponse HttpClient::request(const std::string &method,
                                 const std::string &url,
                                 const std::vector<std::pair<std::string, std::string>> &headers,
                                 const std::string &body,
                                 long timeout_s) {
  const auto &api = curl_api();
  api.curl_easy_reset(curl_);

  curl_slist *hdrs = nullptr;
  bool has_expect = false;
  for (const auto &kv : headers) {
    std::string lower = kv.first;
    for (char &c : lower) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (lower == "expect") has_expect = true;
    std::string line = kv.first + ": " + kv.second;
    hdrs = api.curl_slist_append(hdrs, line.c_str());
  }
  if (!has_expect) {
    // Disable libcurl's 100-continue delay on PUT/POST.
    hdrs = api.curl_slist_append(hdrs, "Expect:");
  }

  HttpResponse resp;
  api.curl_easy_setopt(curl_, kCurlOptUrl, url.c_str());
  api.curl_easy_setopt(curl_, kCurlOptCustomRequest, method.c_str());
  api.curl_easy_setopt(curl_, kCurlOptFollowLocation, 0L);
  api.curl_easy_setopt(curl_, kCurlOptNoSignal, 1L);
  api.curl_easy_setopt(curl_, kCurlOptTimeout, timeout_s);
  api.curl_easy_setopt(curl_, kCurlOptHttpHeader, hdrs);
  api.curl_easy_setopt(curl_, kCurlOptWriteFunction, write_to_string);
  api.curl_easy_setopt(curl_, kCurlOptWriteData, &resp.body);
  if (!body.empty()) {
    api.curl_easy_setopt(curl_, kCurlOptPostFields, body.data());
    api.curl_easy_setopt(curl_, kCurlOptPostFieldSizeLarge, static_cast<int64_t>(body.size()));
  }

  int rc = api.curl_easy_perform(curl_);
  api.curl_slist_free_all(hdrs);
  if (rc != 0) {
    throw std::runtime_error(std::string("HTTP request failed: ") + api.curl_easy_strerror(rc));
  }
  api.curl_easy_getinfo(curl_, kCurlInfoResponseCode, &resp.status);
  return resp;
}

HttpResponse HttpClient::put_stream(const std::string &url,
                                    const std::vector<std::pair<std::string, std::string>> &headers,
                                    int64_t content_length,
                                    std::function<size_t(char *, size_t)> read_cb,
                                    long timeout_s) {
  const auto &api = curl_api();
  api.curl_easy_reset(curl_);

  curl_slist *hdrs = nullptr;
  bool has_expect = false;
  for (const auto &kv : headers) {
    std::string lower = kv.first;
    for (char &c : lower) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (lower == "expect") has_expect = true;
    std::string line = kv.first + ": " + kv.second;
    hdrs = api.curl_slist_append(hdrs, line.c_str());
  }
  if (!has_expect) {
    hdrs = api.curl_slist_append(hdrs, "Expect:");
  }

  ReadCtx rctx{std::move(read_cb)};
  HttpResponse resp;
  api.curl_easy_setopt(curl_, kCurlOptUrl, url.c_str());
  api.curl_easy_setopt(curl_, kCurlOptUpload, 1L);
  api.curl_easy_setopt(curl_, kCurlOptInfileSizeLarge, content_length);
  api.curl_easy_setopt(curl_, kCurlOptReadFunction, read_from_cb);
  api.curl_easy_setopt(curl_, kCurlOptReadData, &rctx);
  api.curl_easy_setopt(curl_, kCurlOptFollowLocation, 0L);
  api.curl_easy_setopt(curl_, kCurlOptNoSignal, 1L);
  api.curl_easy_setopt(curl_, kCurlOptTimeout, timeout_s);
  api.curl_easy_setopt(curl_, kCurlOptHttpHeader, hdrs);
  api.curl_easy_setopt(curl_, kCurlOptWriteFunction, write_to_string);
  api.curl_easy_setopt(curl_, kCurlOptWriteData, &resp.body);

  int rc = api.curl_easy_perform(curl_);
  api.curl_slist_free_all(hdrs);
  if (rc != 0) {
    // Never include the presigned URL in error messages or logs.
    throw std::runtime_error(std::string("Storage upload PUT failed: ") + api.curl_easy_strerror(rc));
  }
  api.curl_easy_getinfo(curl_, kCurlInfoResponseCode, &resp.status);
  return resp;
}

}  // namespace storage
