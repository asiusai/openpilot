#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace storage {

struct HttpResponse {
  long status = 0;
  std::string body;
};

struct UrlParts {
  std::string scheme;
  std::string host;
  std::string netloc;  // host[:port]
  std::string path_and_query;
  int port = -1;
  bool has_userinfo = false;
};

bool parse_url(const std::string &url, UrlParts &out);
std::string validate_service_host(const std::string &raw, const std::string &scheme);
std::string url_encode_query_value(const std::string &value);

class HttpClient {
public:
  HttpClient();
  ~HttpClient();
  HttpClient(const HttpClient &) = delete;
  HttpClient &operator=(const HttpClient &) = delete;

  HttpResponse request(const std::string &method,
                       const std::string &url,
                       const std::vector<std::pair<std::string, std::string>> &headers,
                       const std::string &body,
                       long timeout_s = 30);

  // Streaming PUT: read_cb(dst, max_len) returns bytes read (0 on EOF, SIZE_MAX on error).
  HttpResponse put_stream(const std::string &url,
                          const std::vector<std::pair<std::string, std::string>> &headers,
                          int64_t content_length,
                          std::function<size_t(char *, size_t)> read_cb,
                          long timeout_s = 120);

private:
  void *curl_ = nullptr;
};

}  // namespace storage
