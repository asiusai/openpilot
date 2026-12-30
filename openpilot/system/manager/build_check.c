#include <dirent.h>
#include <errno.h>
#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/utsname.h>

#ifdef __APPLE__
#define ST_MTIME_SEC(st) ((long long)(st).st_mtimespec.tv_sec)
#define ST_MTIME_NSEC(st) ((long long)(st).st_mtimespec.tv_nsec)
#else
#define ST_MTIME_SEC(st) ((long long)(st).st_mtim.tv_sec)
#define ST_MTIME_NSEC(st) ((long long)(st).st_mtim.tv_nsec)
#endif

static uint64_t fnv1a_64(const char *s) {
  uint64_t h = 14695981039346656037ULL;
  for (const unsigned char *p = (const unsigned char *)s; *p; ++p) {
    h ^= (uint64_t)*p;
    h *= 1099511628211ULL;
  }
  return h;
}

static bool should_skip_dir_entry(const char *name) {
  if (strcmp(name, ".") == 0 || strcmp(name, "..") == 0 || strcmp(name, "__pycache__") == 0) {
    return true;
  }
  size_t len = strlen(name);
  if (len >= 4 && strcmp(name + len - 4, ".pyc") == 0) {
    return true;
  }
  return false;
}

static bool check_dir(const char *path, uint64_t exp_count, uint64_t exp_sum, uint64_t exp_xor, bool verbose) {
  DIR *d = opendir(path);
  if (!d) {
    if (verbose) fprintf(stderr, "build_check: opendir failed for %s (%s)\n", path, strerror(errno));
    return false;
  }
  uint64_t count = 0;
  uint64_t sum = 0;
  uint64_t x = 0;
  errno = 0;
  struct dirent *ent;
  while ((ent = readdir(d)) != NULL) {
    if (should_skip_dir_entry(ent->d_name)) continue;
    uint64_t h = fnv1a_64(ent->d_name);
    count++;
    sum += h;
    x ^= h;
  }
  int read_err = errno;
  closedir(d);
  if (read_err != 0) {
    if (verbose) fprintf(stderr, "build_check: readdir failed for %s (%s)\n", path, strerror(read_err));
    return false;
  }
  if (count != exp_count || sum != exp_sum || x != exp_xor) {
    if (verbose) {
      fprintf(stderr, "build_check: dir changed %s (count %" PRIu64 " vs %" PRIu64 ")\n", path, count, exp_count);
    }
    return false;
  }
  return true;
}

int main(int argc, char **argv) {
  bool verbose = false;
  const char *stamp_path = NULL;
  for (int i = 1; i < argc; ++i) {
    if (strcmp(argv[i], "--verbose") == 0 || strcmp(argv[i], "-v") == 0) {
      verbose = true;
    } else if (!stamp_path) {
      stamp_path = argv[i];
    } else {
      fprintf(stderr, "usage: build_check [--verbose] <stamp_path>\n");
      return 2;
    }
  }
  if (!stamp_path) {
    fprintf(stderr, "usage: build_check [--verbose] <stamp_path>\n");
    return 2;
  }

  FILE *f = fopen(stamp_path, "r");
  if (!f) {
    if (verbose) fprintf(stderr, "build_check: missing stamp %s (%s)\n", stamp_path, strerror(errno));
    return 1;
  }
  static char io_buf[65536];
  setvbuf(f, io_buf, _IOFBF, sizeof(io_buf));

  struct utsname uts;
  if (uname(&uts) != 0) {
    fclose(f);
    return 1;
  }

  char line[8192];
  if (!fgets(line, sizeof(line), f) || strcmp(line, "V 1\n") != 0) {
    if (verbose) fprintf(stderr, "build_check: invalid header\n");
    fclose(f);
    return 1;
  }

  uint64_t records = 0;
  bool saw_end = false;

  while (fgets(line, sizeof(line), f)) {
    size_t len = strlen(line);
    if (len == 0 || line[len - 1] != '\n') {
      if (verbose) fprintf(stderr, "build_check: truncated or overlong line\n");
      fclose(f);
      return 1;
    }
    line[len - 1] = '\0';

    if (strncmp(line, "END ", 4) == 0) {
      uint64_t expected_records = 0;
      if (sscanf(line + 4, "%" SCNu64, &expected_records) != 1 || expected_records != records) {
        if (verbose) fprintf(stderr, "build_check: record count mismatch\n");
        fclose(f);
        return 1;
      }
      saw_end = true;
      break;
    }

    records++;

    if (strncmp(line, "FILE ", 5) == 0) {
      long long mtime_s = 0, mtime_ns = 0, size = 0;
      unsigned long long ino = 0;
      unsigned int mode = 0;
      int path_off = 0;
      if (sscanf(line + 5, "%lld %lld %lld %llu %x %n", &mtime_s, &mtime_ns, &size, &ino, &mode, &path_off) != 5 || path_off <= 0) {
        if (verbose) fprintf(stderr, "build_check: malformed FILE record\n");
        fclose(f);
        return 1;
      }
      const char *path = line + 5 + path_off;
      struct stat st;
      if (stat(path, &st) != 0) {
        if (verbose) fprintf(stderr, "build_check: missing file %s (%s)\n", path, strerror(errno));
        fclose(f);
        return 1;
      }
      if (ST_MTIME_SEC(st) != mtime_s ||
          ST_MTIME_NSEC(st) != mtime_ns ||
          (long long)st.st_size != size ||
          (unsigned long long)st.st_ino != ino ||
          (unsigned int)st.st_mode != mode) {
        if (verbose) fprintf(stderr, "build_check: changed file %s\n", path);
        fclose(f);
        return 1;
      }
    } else if (strncmp(line, "ABSENT ", 7) == 0) {
      const char *path = line + 7;
      struct stat st;
      if (lstat(path, &st) == 0 || (errno != ENOENT && errno != ENOTDIR)) {
        if (verbose) fprintf(stderr, "build_check: expected absent %s\n", path);
        fclose(f);
        return 1;
      }
    } else if (strncmp(line, "DIR ", 4) == 0) {
      uint64_t exp_count = 0, exp_sum = 0, exp_xor = 0;
      int path_off = 0;
      if (sscanf(line + 4, "%" SCNu64 " %" SCNx64 " %" SCNx64 " %n", &exp_count, &exp_sum, &exp_xor, &path_off) != 3 || path_off <= 0) {
        if (verbose) fprintf(stderr, "build_check: malformed DIR record\n");
        fclose(f);
        return 1;
      }
      const char *path = line + 4 + path_off;
      if (!check_dir(path, exp_count, exp_sum, exp_xor, verbose)) {
        fclose(f);
        return 1;
      }
    } else if (strncmp(line, "UNAME ", 6) == 0) {
      char sysname[128] = {0}, machine[128] = {0};
      if (sscanf(line + 6, "%127s %127s", sysname, machine) != 2 ||
          strcmp(sysname, uts.sysname) != 0 ||
          strcmp(machine, uts.machine) != 0) {
        if (verbose) fprintf(stderr, "build_check: uname mismatch\n");
        fclose(f);
        return 1;
      }
    } else if (strncmp(line, "ENV ", 4) == 0) {
      char key[128] = {0}, state[16] = {0};
      int val_off = 0;
      int n = sscanf(line + 4, "%127s %15s%n", key, state, &val_off);
      if (n != 2) {
        if (verbose) fprintf(stderr, "build_check: malformed ENV record\n");
        fclose(f);
        return 1;
      }
      const char *cur = getenv(key);
      if (strcmp(state, "UNSET") == 0) {
        if (cur != NULL) {
          if (verbose) fprintf(stderr, "build_check: env %s now set\n", key);
          fclose(f);
          return 1;
        }
      } else if (strcmp(state, "SET") == 0) {
        const char *exp_val = (line[4 + val_off] == ' ') ? (line + 4 + val_off + 1) : "";
        if (cur == NULL || strcmp(cur, exp_val) != 0) {
          if (verbose) fprintf(stderr, "build_check: env %s mismatch\n", key);
          fclose(f);
          return 1;
        }
      } else {
        fclose(f);
        return 1;
      }
    } else {
      if (verbose) fprintf(stderr, "build_check: unknown record\n");
      fclose(f);
      return 1;
    }
  }

  // Ensure no trailing data after END
  if (!saw_end || fgets(line, sizeof(line), f) != NULL) {
    if (verbose) fprintf(stderr, "build_check: missing END marker\n");
    fclose(f);
    return 1;
  }

  fclose(f);
  return 0;
}
