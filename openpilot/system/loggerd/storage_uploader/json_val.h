#pragma once

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace storage {

// Lightweight JSON value preserving exact 64-bit integers and sorted object keys
// so canonical() matches Python's json.dumps(v, sort_keys=True, separators=(',', ':'), ensure_ascii=False).
struct JsonVal {
  enum class Type { Null, Bool, Int, Double, String, Array, Object };

  Type type = Type::Null;
  bool b = false;
  int64_t i = 0;
  double d = 0.0;
  std::string s;
  std::vector<JsonVal> arr;
  std::map<std::string, JsonVal> obj;

  JsonVal() = default;
  JsonVal(std::nullptr_t) : type(Type::Null) {}
  JsonVal(bool v) : type(Type::Bool), b(v) {}
  JsonVal(int v) : type(Type::Int), i(v) {}
  JsonVal(int64_t v) : type(Type::Int), i(v) {}
  JsonVal(uint64_t v) : type(Type::Int), i(static_cast<int64_t>(v)) {}
  JsonVal(double v) : type(Type::Double), d(v) {}
  JsonVal(const char *v) : type(Type::String), s(v ? v : "") {}
  JsonVal(std::string v) : type(Type::String), s(std::move(v)) {}
  JsonVal(std::vector<JsonVal> v) : type(Type::Array), arr(std::move(v)) {}
  JsonVal(std::map<std::string, JsonVal> v) : type(Type::Object), obj(std::move(v)) {}

  static JsonVal array(std::vector<JsonVal> v = {}) { return JsonVal(std::move(v)); }
  static JsonVal object(std::map<std::string, JsonVal> v = {}) { return JsonVal(std::move(v)); }

  bool is_null() const { return type == Type::Null; }
  bool is_bool() const { return type == Type::Bool; }
  bool is_int() const { return type == Type::Int; }
  bool is_number() const { return type == Type::Int || type == Type::Double; }
  bool is_string() const { return type == Type::String; }
  bool is_array() const { return type == Type::Array; }
  bool is_object() const { return type == Type::Object; }

  int64_t as_int(int64_t fallback = 0) const {
    if (type == Type::Int) return i;
    if (type == Type::Double) return static_cast<int64_t>(d);
    return fallback;
  }

  double as_double(double fallback = 0.0) const {
    if (type == Type::Double) return d;
    if (type == Type::Int) return static_cast<double>(i);
    return fallback;
  }

  const JsonVal *get(const std::string &key) const {
    if (type != Type::Object) return nullptr;
    auto it = obj.find(key);
    return it == obj.end() ? nullptr : &it->second;
  }

  bool has(const std::string &key) const { return get(key) != nullptr; }

  std::string str(const std::string &key, const std::string &fallback = "") const {
    const JsonVal *v = get(key);
    return (v && v->is_string()) ? v->s : fallback;
  }

  std::string dump() const {
    std::string out;
    dump_to(out);
    return out;
  }

  static void escape_string(const std::string &in, std::string &out) {
    out.push_back('"');
    for (unsigned char c : in) {
      switch (c) {
        case '"': out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\b': out += "\\b"; break;
        case '\f': out += "\\f"; break;
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        default:
          if (c < 0x20) {
            char buf[8];
            std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
            out += buf;
          } else {
            out.push_back(static_cast<char>(c));
          }
          break;
      }
    }
    out.push_back('"');
  }

  void dump_to(std::string &out) const {
    switch (type) {
      case Type::Null:
        out += "null";
        break;
      case Type::Bool:
        out += b ? "true" : "false";
        break;
      case Type::Int:
        out += std::to_string(i);
        break;
      case Type::Double: {
        if (!std::isfinite(d)) {
          out += "null";
        } else {
          char buf[64];
          std::snprintf(buf, sizeof(buf), "%.17g", d);
          std::string num(buf);
          // Match Python float representation when no decimal/exponent present.
          if (num.find('.') == std::string::npos && num.find('e') == std::string::npos &&
              num.find('E') == std::string::npos) {
            num += ".0";
          }
          out += num;
        }
        break;
      }
      case Type::String:
        escape_string(s, out);
        break;
      case Type::Array:
        out.push_back('[');
        for (size_t idx = 0; idx < arr.size(); ++idx) {
          if (idx > 0) out.push_back(',');
          arr[idx].dump_to(out);
        }
        out.push_back(']');
        break;
      case Type::Object: {
        out.push_back('{');
        bool first = true;
        for (const auto &kv : obj) {
          if (!first) out.push_back(',');
          first = false;
          escape_string(kv.first, out);
          out.push_back(':');
          kv.second.dump_to(out);
        }
        out.push_back('}');
        break;
      }
    }
  }

  static JsonVal parse(const std::string &input) {
    Parser p{input, 0};
    JsonVal v = p.parse_value(0);
    p.skip_ws();
    if (p.pos != input.size()) {
      throw std::runtime_error("unexpected trailing data in JSON");
    }
    return v;
  }

private:
  struct Parser {
    const std::string &in;
    size_t pos;

    void skip_ws() {
      while (pos < in.size()) {
        char c = in[pos];
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
          ++pos;
        } else {
          break;
        }
      }
    }

    char peek() {
      skip_ws();
      if (pos >= in.size()) throw std::runtime_error("unexpected end of JSON");
      return in[pos];
    }

    JsonVal parse_value(int depth) {
      if (depth > 128) throw std::runtime_error("JSON nesting too deep");
      char c = peek();
      if (c == 'n') return parse_literal("null", JsonVal(nullptr));
      if (c == 't') return parse_literal("true", JsonVal(true));
      if (c == 'f') return parse_literal("false", JsonVal(false));
      if (c == '"') return JsonVal(parse_string());
      if (c == '[') return parse_array(depth + 1);
      if (c == '{') return parse_object(depth + 1);
      if (c == '-' || (c >= '0' && c <= '9')) return parse_number();
      throw std::runtime_error("invalid JSON token");
    }

    JsonVal parse_literal(const char *lit, JsonVal val) {
      for (const char *p = lit; *p; ++p) {
        if (pos >= in.size() || in[pos] != *p) throw std::runtime_error("invalid JSON literal");
        ++pos;
      }
      return val;
    }

    static void append_utf8(uint32_t cp, std::string &out) {
      if (cp <= 0x7F) {
        out.push_back(static_cast<char>(cp));
      } else if (cp <= 0x7FF) {
        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
      } else if (cp <= 0xFFFF) {
        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
      } else {
        out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
      }
    }

    uint32_t parse_hex4() {
      if (pos + 4 > in.size()) throw std::runtime_error("truncated unicode escape");
      uint32_t v = 0;
      for (int k = 0; k < 4; ++k) {
        char c = in[pos++];
        v <<= 4;
        if (c >= '0' && c <= '9') v |= static_cast<uint32_t>(c - '0');
        else if (c >= 'a' && c <= 'f') v |= static_cast<uint32_t>(c - 'a' + 10);
        else if (c >= 'A' && c <= 'F') v |= static_cast<uint32_t>(c - 'A' + 10);
        else throw std::runtime_error("invalid unicode hex");
      }
      return v;
    }

    std::string parse_string() {
      if (in[pos++] != '"') throw std::runtime_error("expected '\"'");
      std::string out;
      while (pos < in.size()) {
        char c = in[pos++];
        if (c == '"') return out;
        if (c == '\\') {
          if (pos >= in.size()) throw std::runtime_error("truncated escape");
          char esc = in[pos++];
          switch (esc) {
            case '"': out.push_back('"'); break;
            case '\\': out.push_back('\\'); break;
            case '/': out.push_back('/'); break;
            case 'b': out.push_back('\b'); break;
            case 'f': out.push_back('\f'); break;
            case 'n': out.push_back('\n'); break;
            case 'r': out.push_back('\r'); break;
            case 't': out.push_back('\t'); break;
            case 'u': {
              uint32_t cp = parse_hex4();
              if (cp >= 0xD800 && cp <= 0xDBFF) {
                if (pos + 2 > in.size() || in[pos] != '\\' || in[pos + 1] != 'u') {
                  throw std::runtime_error("invalid surrogate pair");
                }
                pos += 2;
                uint32_t lo = parse_hex4();
                if (lo < 0xDC00 || lo > 0xDFFF) throw std::runtime_error("invalid low surrogate");
                cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
              }
              append_utf8(cp, out);
              break;
            }
            default: throw std::runtime_error("invalid JSON escape");
          }
        } else {
          if (static_cast<unsigned char>(c) < 0x20) {
            throw std::runtime_error("unescaped control character in JSON string");
          }
          out.push_back(c);
        }
      }
      throw std::runtime_error("unterminated JSON string");
    }

    JsonVal parse_number() {
      size_t start = pos;
      if (in[pos] == '-') ++pos;
      if (pos >= in.size() || !std::isdigit(static_cast<unsigned char>(in[pos]))) {
        throw std::runtime_error("invalid JSON number");
      }
      if (in[pos] == '0') {
        ++pos;
      } else {
        while (pos < in.size() && std::isdigit(static_cast<unsigned char>(in[pos]))) ++pos;
      }
      bool is_float = false;
      if (pos < in.size() && in[pos] == '.') {
        is_float = true;
        ++pos;
        if (pos >= in.size() || !std::isdigit(static_cast<unsigned char>(in[pos]))) {
          throw std::runtime_error("invalid JSON fraction");
        }
        while (pos < in.size() && std::isdigit(static_cast<unsigned char>(in[pos]))) ++pos;
      }
      if (pos < in.size() && (in[pos] == 'e' || in[pos] == 'E')) {
        is_float = true;
        ++pos;
        if (pos < in.size() && (in[pos] == '+' || in[pos] == '-')) ++pos;
        if (pos >= in.size() || !std::isdigit(static_cast<unsigned char>(in[pos]))) {
          throw std::runtime_error("invalid JSON exponent");
        }
        while (pos < in.size() && std::isdigit(static_cast<unsigned char>(in[pos]))) ++pos;
      }
      std::string slice = in.substr(start, pos - start);
      if (!is_float) {
        char *endp = nullptr;
        errno = 0;
        long long iv = std::strtoll(slice.c_str(), &endp, 10);
        if (errno == 0 && endp && *endp == '\0') {
          return JsonVal(static_cast<int64_t>(iv));
        }
      }
      char *endp = nullptr;
      double dv = std::strtod(slice.c_str(), &endp);
      if (!endp || *endp != '\0') throw std::runtime_error("invalid JSON float");
      return JsonVal(dv);
    }

    JsonVal parse_array(int depth) {
      ++pos;  // '['
      std::vector<JsonVal> items;
      if (peek() == ']') {
        ++pos;
        return JsonVal(std::move(items));
      }
      while (true) {
        items.push_back(parse_value(depth));
        char c = peek();
        if (c == ']') {
          ++pos;
          return JsonVal(std::move(items));
        }
        if (c != ',') throw std::runtime_error("expected ',' or ']' in array");
        ++pos;
      }
    }

    JsonVal parse_object(int depth) {
      ++pos;  // '{'
      std::map<std::string, JsonVal> map;
      if (peek() == '}') {
        ++pos;
        return JsonVal(std::move(map));
      }
      while (true) {
        if (peek() != '"') throw std::runtime_error("expected string key in object");
        std::string key = parse_string();
        if (peek() != ':') throw std::runtime_error("expected ':' after object key");
        ++pos;
        map[std::move(key)] = parse_value(depth);
        char c = peek();
        if (c == '}') {
          ++pos;
          return JsonVal(std::move(map));
        }
        if (c != ',') throw std::runtime_error("expected ',' or '}' in object");
        ++pos;
      }
    }
  };
};

}  // namespace storage
