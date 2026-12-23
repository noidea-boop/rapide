
#include <android_native_app_glue.h>
#include <android/imagedecoder.h>
#include <android/bitmap.h>
#include <android/configuration.h>
#include <android/data_space.h>
#include <android/log.h>
#include <android/native_window.h>
#include <android/choreographer.h>
#include <EGL/egl.h>
#include <GLES3/gl3.h>
#include <fcntl.h>
#include <unistd.h>
#include <dirent.h>
#include <errno.h>
#include <time.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/system_properties.h>
#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <condition_variable>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#ifndef EGL_OPENGL_ES3_BIT
#define EGL_OPENGL_ES3_BIT 0x40
#endif

// ------------------------------------------------------------------ tunables
static const bool    kStats      = false;  // overlay + per-second telemetry log. Tap the overlay to write the log file
static const char*   kRoot       = "/storage/emulated/0";
static const int     kThumb      = 320;    // thumbnail short side (px)
static const int     kThumbMax   = 1024;   // thumbnail long side cap (px)
static const size_t  kMaxPixels  = 40u * 1000 * 1000;   // refuse any single decode bigger than this (160 MB as RGBA)
static const size_t  kMaxTex     = 160;    // GPU thumbnail cache (textures)
static const int     kWorkers    = 3;      // decode threads (the first two also warm the disk cache when idle)
static const int     kScanThreads = 4;     // parallel directory walkers
static const size_t  kDoneCap    = 24;     // decoded-but-not-uploaded cap
static const int     kWarm       = 12;     // folder list: pre-decode this many thumbs per visible folder
static const int     kFullKeep   = 5;      // viewer: screen-sized textures kept (current +-2)
static const float   kMaxZoom    = 8.f;    // viewer: pinch limit (multiple of fit-to-screen); hard clamp
static const float   kDoubleTapZoom = 3.f; // viewer: double tap toggles 1x <-> this, instantly
static const float   kTargetHz   = 240.f;  // asked of the compositor; it is a hint. Set to your panel's rate if the log shows it fell to 60
static const double  kRescanMs   = 3000;   // returning to the folder list rescans at most this often
static const float   kFlingFriction = 2.5f;   // list/grid coast: exponential decay per second (higher = stops sooner)
static const float   kFlingMinVel   = 150.f;  // dp/s needed at release to start coasting
static const float   kFlingStopVel  = 10.f;   // dp/s below which the coast ends
static const float   kFlingMaxVel   = 8000.f; // dp/s cap on release speed
static const float   kFlingMaxDt    = 0.05f;  // s, longest step integrated after a late frame
static const double  kVelWindowMs   = 80;     // release speed is measured over this much recent touch history
static const double  kVelPauseMs    = 50;     // finger still this long before release: no fling

static std::atomic<int> hiWaitMs{0}, hiDecMs{0}, hiUpMs{0};
static std::atomic<int64_t> hiAsk{0};
static double nowMs() {
  timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}

// ------------------------------------------------------------------ data
// Images are addressed by their index in `imgs`. A rescan that changes anything bumps `epoch`; every job, result and
// texture carries the epoch it was made in, and anything from an older epoch is dropped on arrival.
struct Img { int64_t id; std::string path; int64_t mt; };          // id = 62-bit hash of path (names the disk-cache file)
struct Folder { std::string name; std::vector<int> items; };       // items: indexes into imgs
struct ScanRes { std::vector<Img> imgs; std::vector<Folder> folders; bool denied = false; };
struct Buf { std::unique_ptr<uint8_t[]> p; size_t n = 0; };        // uninitialised pixel buffer (no memset of 64 MB hi-res decodes)
struct Job { int idx = 0; uint32_t epoch = 0; int64_t id = 0, mt = 0; const std::string* path = nullptr; uint8_t mode = 0; };   // path points into `imgs`: dereferenced only under `mu`, and `imgs` is only replaced under `mu` together with every queue holding such pointers
struct FullReq { int idx = 0, pos = 0; uint32_t epoch = 0; bool hi = false; int w = 0, h = 0; std::string path; uint8_t mode = 0; };
struct Res { int idx = 0, pos = 0; uint32_t epoch = 0; bool full = false, hi = false; int w = 0, h = 0; Buf px; };
struct Rdy { int idx, pos; uint32_t epoch; bool full, hi; GLuint t; int w, h; };   // uploaded texture handed back to main; w == 0 -> failed
struct RdyBatch { std::vector<Rdy> items; GLsync sync = nullptr; };               // one upload batch; main adopts it once `sync` has signalled
enum { S_NONE, S_REQ, S_READY, S_FAIL };
struct Slot { GLuint t = 0; uint16_t w = 0, h = 0; uint32_t use = 0; uint8_t st = S_NONE, fl = 0, bad = 0; };   // per image; fl: screen-sized decode requested; bad: that decode failed
struct FTex { GLuint t = 0; int w = 0, h = 0, idx = -1, pos = 0; };

// Color handling. SRGB: the decoder converts every image (Display P3 etc.) to sRGB, which is what we draw in.
// DEVICE_DEFAULT: no conversion, pixels stay in the file's own color space.
// The sRGB switch in the full view, for a wide-gamut (Display P3) screen that shows raw pixel values in P3.
// On (COLOR_SRGB): images are converted to Display P3 values while decoding, so sRGB images look like real sRGB on that
// screen instead of oversaturated. Same idea as mpv's target-prim. Off (COLOR_DEVICE_DEFAULT): no conversion.
// Each mode has its own disk cache, and every job carries the mode it was created in, so a decode that is still running
// during a switch finishes into the right cache.
enum ColorMode { COLOR_SRGB, COLOR_DEVICE_DEFAULT };
static ColorMode colorMode = COLOR_DEVICE_DEFAULT;   // main thread only

static android_app* app;
static ALooper* mainLooper;
static float dp = 2.6f;
static double tStart, firstThumb, cpuAvg;
static bool dirty = true, needScan = true;
static uint32_t epoch = 1, frameNo;

static std::vector<Img> imgs;          // main thread only
static std::vector<Folder> folders;    // main thread only
static std::vector<Slot> slots;        // main thread only, parallel to imgs: the dense replacement for every per-cell hash lookup
static std::vector<int> resident;      // indexes of slots that own a texture (for eviction)

// shared with worker threads (guarded by mu)
static std::mutex mu;
static std::condition_variable cv, cvUp;
static std::deque<Job> wanted;
static std::vector<Job> warmList;
static size_t warmPos;
static std::string cacheDirs[2], logPath, settingsPath;   // cacheDirs: one per ColorMode, fixed after startup
static std::deque<Res> done;
static std::vector<RdyBatch> ready;
static std::vector<RdyBatch> pending;   // main thread only: batches whose fence has not signalled yet
static std::vector<GLuint> trash;
static std::deque<FullReq> fullQ;
static std::atomic<bool> quitting{false};
static std::atomic<bool> interacting{false};   // finger down or list coasting: the cache warmers stand down
static bool scanning, scanReady;
static ScanRes scanRes;
static double scanMs;
static std::thread upT, scanT, purgeT;

// view state
enum { LIST, GRID, VIEW };
static int view = LIST, curFolder, viewPos, scrollDir = 1, viewDir = 1;
static float listScroll, gridScroll, scrollVel, prevScroll;
static bool touching, vsyncPosted, moved;
struct Fling { float dist, dur, prev; };
static Fling listF; static int64_t listT;
static float flingVel;                // signed px/s, + = scrolling down the content. Tracked while dragging, coasted after release
static bool caughtFling;              // this touch stopped a coast, so it must not also count as a tap
static int64_t lastVs;
static int curW, curH, cols = 3;
static float gap = 2, cellSz = 100, pitch = 102, rowH = 160, gx0;   // whole pixels: see metrics()
static double scanStartMs;

// GL state
static EGLDisplay dpy = EGL_NO_DISPLAY;
static EGLSurface surf = EGL_NO_SURFACE, pb = EGL_NO_SURFACE;
static EGLContext ctx = EGL_NO_CONTEXT, ctx2 = EGL_NO_CONTEXT;
static EGLConfig cfg;
static std::atomic<int> upState{0};   // upload thread: 0 starting, 1 ok, 2 failed (main uploads inline)
static GLuint prog, tprog, grayTex, offTex, onTex, knobTex, fontTex, tvao, tvbo;
static GLint uRect, uUV, uScr, tScr;

// viewer
static FTex fulls[kFullKeep + 1];
static FTex hiT;                      // high-resolution decode of the current photo, used while zoomed
static int hiReqIdx = -1;
static int hiCap = 4096;
static float zoom = 1, panX, panY;
static bool pinching, gestureZoom, ignoreTouch, sideTouch;
static float pinchX, pinchY, pinchDist, panStartX, tx0, ty0, tlx, tly, lastTapX, lastTapY;
static double lastTapT;
static std::vector<int> wantIdx;

// telemetry
static std::deque<std::string> logQ;
static std::atomic<int64_t> decN{0}, decUs{0}, decMaxUs{0}, upN{0}, upUs{0}, fdN{0}, fdUs{0}, fdMaxUs{0};
static double pDrain, pDraw, pPub, pStat, pSwap, latSum, latMax, evMs, statsLast, copiedUntil, panelHz = 60;
static int latN, dropLines, stN, stDrops, shN, shDrops;
static double stWorst, shWorst, stMin = 1e9, shMin;
static float ovlW, ovlH;

static void lg(const char* fmt, ...) {
  char b[220];
  int n = snprintf(b, sizeof b, "%6.1fs ", (nowMs() - tStart) / 1000.0);
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(b + n, sizeof b - n, fmt, ap);
  va_end(ap);
  logQ.push_back(b);
  if (logQ.size() > 400) logQ.pop_front();
  __android_log_print(ANDROID_LOG_INFO, "brute", "%s", b);
}

// ------------------------------------------------------------------ scanning (no MediaStore)
static int64_t hashPath(const std::string& s) {   // FNV-1a, 62 bits
  uint64_t h = 1469598103934665603ULL;
  for (unsigned char c : s) { h ^= c; h *= 1099511628211ULL; }
  return (int64_t) (h & ((1ULL << 62) - 1));
}

static bool isImg(const char* n) {
  const char* d = strrchr(n, '.');
  if (!d || !d[1]) return false;
  d++;
  size_t l = strlen(d);
  if (l > 4) return false;
  char e[5];
  for (size_t i = 0; i <= l; i++) e[i] = (char) tolower((unsigned char) d[i]);
  static const char* ok[] = {"jpg", "jpeg", "png", "webp", "gif", "bmp", "heic", "heif", "avif", "dng"};
  for (const char* o : ok) if (!strcmp(e, o)) return true;
  return false;
}

struct ScanCtx {
  std::mutex m;
  std::condition_variable c;
  std::vector<std::string> stack;
  int active = 0;
  std::atomic<bool> denied{false};
};

// One directory: images go to `out`, subdirectories to `subs`. Hidden entries (.thumbnails, .trashed-*) are skipped,
// "Android/" at the root is skipped (data/obb are walled off anyway), and a .nomedia file hides the whole subtree.
static void walkDir(ScanCtx& sc, const std::string& dir, std::vector<std::string>& subs, std::vector<Img>& out) {
  DIR* d = opendir(dir.c_str());
  if (!d) {
    if (errno == EACCES && dir == kRoot) sc.denied = true;
    return;
  }
  const int dfd = dirfd(d);
  const bool atRoot = dir == kRoot;
  const size_t mark = out.size();
  bool nomedia = false;
  while (dirent* e = readdir(d)) {
    if (quitting) break;
    const char* n = e->d_name;
    if (n[0] == '.') { if (!strcmp(n, ".nomedia")) nomedia = true; continue; }
    unsigned char ty = e->d_type;
    struct stat st;
    bool haveSt = false;
    if (ty == DT_UNKNOWN || ty == DT_LNK) {
      if (fstatat(dfd, n, &st, 0) != 0) continue;
      ty = S_ISDIR(st.st_mode) ? DT_DIR : S_ISREG(st.st_mode) ? DT_REG : DT_UNKNOWN;
      haveSt = true;
    }
    if (ty == DT_DIR) {
      if (atRoot && !strcmp(n, "Android")) continue;
      subs.push_back(dir + "/" + n);
    } else if (ty == DT_REG && isImg(n)) {
      if (!haveSt && fstatat(dfd, n, &st, 0) != 0) continue;
      if (st.st_size <= 0) continue;
      std::string p = dir + "/" + n;
      int64_t id = hashPath(p);
      out.push_back(Img{id, std::move(p), (int64_t) st.st_mtime});
    }
  }
  closedir(d);
  if (nomedia) { subs.clear(); out.resize(mark); }
}

static void scanWalker(ScanCtx& sc, std::vector<Img>& out) {
  for (;;) {
    std::string dir;
    {
      std::unique_lock<std::mutex> lk(sc.m);
      sc.c.wait(lk, [&] { return quitting || !sc.stack.empty() || sc.active == 0; });
      if (quitting || sc.stack.empty()) return;   // empty + nobody active = the walk is over
      dir = std::move(sc.stack.back());
      sc.stack.pop_back();
      sc.active++;
    }
    std::vector<std::string> subs;
    walkDir(sc, dir, subs, out);
    {
      std::lock_guard<std::mutex> lk(sc.m);
      for (auto& s : subs) sc.stack.push_back(std::move(s));
      sc.active--;
    }
    sc.c.notify_all();
  }
}

// Deletes thumbnails whose photo was deleted, moved or edited. Runs on the scan thread, after the result is handed over.
static void pruneCache(const std::string& cacheDir, const std::vector<std::string>& keep) {   // keep: sorted cache file names
  DIR* d = opendir(cacheDir.c_str());
  if (!d) return;
  const int dfd = dirfd(d);
  const time_t now = time(nullptr);
  while (dirent* e = readdir(d)) {
    if (quitting) break;
    const char* n = e->d_name;
    if (n[0] == '.') continue;
    const size_t l = strlen(n);
    if (l > 2 && !strcmp(n + l - 2, ".j")) {
      if (!std::binary_search(keep.begin(), keep.end(), std::string(n))) unlinkat(dfd, n, 0);
    } else {   // temp file of a write: remove only if it is old, i.e. left behind by a crash
      struct stat st;
      if (fstatat(dfd, n, &st, 0) == 0 && now - st.st_mtime > 3600) unlinkat(dfd, n, 0);
    }
  }
  closedir(d);
}

static std::string idxPath;   // last scan's photo list, so startup doesn't wait for a walk

static void buildFolders(ScanRes& r) {
  std::vector<std::string> dirs;             // full path of each folder, parallel to r.folders
  std::unordered_map<std::string, int> fm;   // folders in order of their newest image
  fm.reserve(256);
  for (size_t i = 0; i < r.imgs.size(); i++) {
    const std::string& p = r.imgs[i].path;
    std::string dir = p.substr(0, p.rfind('/'));
    auto it = fm.find(dir);
    int fi;
    if (it == fm.end()) {
      fi = (int) r.folders.size();
      size_t s2 = dir.rfind('/');
      r.folders.push_back(Folder{dir.substr(s2 == std::string::npos ? 0 : s2 + 1), {}});
      dirs.push_back(dir);
      fm.emplace(std::move(dir), fi);
    } else {
      fi = it->second;
    }
    r.folders[fi].items.push_back((int) i);
  }
  // Same name in several places: add the parent ("DCIM/Camera"), and if that still collides, the whole path from the root.
  for (int pass = 0; pass < 2; pass++) {
    std::unordered_map<std::string, int> count;
    for (auto& f : r.folders) count[f.name]++;
    const size_t rootLen = strlen(kRoot);
    for (size_t i = 0; i < r.folders.size(); i++) {
      if (count[r.folders[i].name] < 2 || dirs[i].size() <= rootLen) continue;
      const std::string rel = dirs[i].substr(rootLen + 1);
      size_t cut = rel.rfind('/');
      if (pass == 1 || cut == std::string::npos || cut == 0) { r.folders[i].name = "/" + rel; continue; }
      cut = rel.rfind('/', cut - 1);
      r.folders[i].name = cut == std::string::npos ? rel : rel.substr(cut + 1);
    }
  }
}

static void saveIndex(const std::vector<Img>& v) {
  if (v.empty()) { remove(idxPath.c_str()); return; }
  const std::string tmp = idxPath + ".tmp";
  FILE* f = fopen(tmp.c_str(), "wb");
  if (!f) return;
  for (const Img& m : v) { fprintf(f, "%lld %s", (long long) m.mt, m.path.c_str()); fputc(0, f); }
  bool ok = !ferror(f);
  if (fclose(f) == 0 && ok) rename(tmp.c_str(), idxPath.c_str());
}

static void loadIndex() {
  FILE* f = fopen(idxPath.c_str(), "rb");
  if (!f) return;
  ScanRes r;
  std::string rec;
  for (int c; (c = fgetc(f)) != EOF;) {
    if (c) { rec += (char) c; continue; }
    const size_t sp = rec.find(' ');
    if (sp != std::string::npos) {
      std::string path = rec.substr(sp + 1);
      const int64_t id = hashPath(path);
      r.imgs.push_back(Img{id, std::move(path), (int64_t) strtoll(rec.c_str(), nullptr, 10)});
    }
    rec.clear();
  }
  fclose(f);
  if (r.imgs.empty()) return;
  buildFolders(r);   // saved already sorted, newest first
  std::lock_guard<std::mutex> lk(mu);
  scanRes = std::move(r);
  scanReady = true;
}

static void scanMain() {
  const double s0 = nowMs();
  ScanCtx sc;
  sc.stack.push_back(kRoot);
  std::vector<std::vector<Img>> parts(kScanThreads);
  std::vector<std::thread> hs;
  for (int i = 1; i < kScanThreads; i++) hs.emplace_back(scanWalker, std::ref(sc), std::ref(parts[i]));
  scanWalker(sc, parts[0]);
  for (auto& t : hs) t.join();

  ScanRes r;
  r.denied = sc.denied;
  size_t total = 0;
  for (auto& p : parts) total += p.size();
  r.imgs.reserve(total);
  for (auto& p : parts) for (auto& m : p) r.imgs.push_back(std::move(m));
  // newest first; path breaks ties so the order does not depend on which thread got there first (the "unchanged" check needs that)
  std::sort(r.imgs.begin(), r.imgs.end(), [](const Img& a, const Img& b) { return a.mt != b.mt ? a.mt > b.mt : a.path < b.path; });
  buildFolders(r);
  if (!r.denied && !quitting) saveIndex(r.imgs);
  std::vector<std::string> keep;
  const bool prune = !r.denied && !r.imgs.empty() && !quitting;
  if (prune) {
    keep.reserve(r.imgs.size());
    for (const Img& m : r.imgs) {
      char b[64];
      snprintf(b, sizeof b, "%llx_%llx.j", (unsigned long long) m.id, (unsigned long long) m.mt);
      keep.push_back(b);
    }
    std::sort(keep.begin(), keep.end());
  }
  {
    std::lock_guard<std::mutex> lk(mu);
    scanRes = std::move(r);
    scanMs = nowMs() - s0;
    scanReady = true;
  }
  ALooper_wake(mainLooper);
  if (prune) for (const std::string& dir : cacheDirs) pruneCache(dir, keep);
  {
    std::lock_guard<std::mutex> lk(mu);
    scanning = false;
  }
  ALooper_wake(mainLooper);
}

static bool startScan() {
  {
    std::lock_guard<std::mutex> lk(mu);
    if (scanning) return false;
    scanning = true;
  }
  if (scanT.joinable()) scanT.join();   // the previous one already cleared `scanning`: it is exiting, this is instant
  scanT = std::thread(scanMain);
  return true;
}

// ------------------------------------------------------------------ GL helpers
static const char* VS = R"(#version 300 es
uniform vec4 uRect;
uniform vec4 uUV;
uniform vec2 uScr;
out vec2 vUV;
void main() {
  vec2 a = vec2(float(gl_VertexID & 1), float(gl_VertexID >> 1));
  vec2 p = uRect.xy + a * uRect.zw;
  gl_Position = vec4(p.x / uScr.x * 2.0 - 1.0, 1.0 - p.y / uScr.y * 2.0, 0.0, 1.0);
  vUV = mix(uUV.xy, uUV.zw, a);
})";

static const char* FS = R"(#version 300 es
precision highp float;
uniform sampler2D uTex;
in vec2 vUV;
out vec4 o;
void main() { o = texture(uTex, vUV); })";

static const char* TVS = R"(#version 300 es
layout(location = 0) in vec2 aPos;
layout(location = 1) in vec2 aUV;
uniform vec2 uScr;
out vec2 vUV;
void main() {
  gl_Position = vec4(aPos.x / uScr.x * 2.0 - 1.0, 1.0 - aPos.y / uScr.y * 2.0, 0.0, 1.0);
  vUV = aUV;
})";

static const char* TFS = R"(#version 300 es
precision highp float;
uniform sampler2D uTex;
in vec2 vUV;
out vec4 o;
void main() { o = vec4(texture(uTex, vUV).r); })";   // white text, premultiplied

static GLuint mkProg(const char* vsrc, const char* fsrc) {
  GLuint p = glCreateProgram();
  const char* src[2] = {vsrc, fsrc};
  const GLenum ty[2] = {GL_VERTEX_SHADER, GL_FRAGMENT_SHADER};
  for (int i = 0; i < 2; i++) {
    GLuint s = glCreateShader(ty[i]);
    glShaderSource(s, 1, &src[i], nullptr);
    glCompileShader(s);
    GLint ok = 0;
    glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
    if (!ok) {
      char b[512];
      glGetShaderInfoLog(s, sizeof b, nullptr, b);
      __android_log_print(ANDROID_LOG_ERROR, "brute", "shader: %s", b);
    }
    glAttachShader(p, s);
  }
  glLinkProgram(p);
  return p;
}

static GLuint newTex(GLint filter = GL_LINEAR) {
  GLuint t;
  glGenTextures(1, &t);
  glBindTexture(GL_TEXTURE_2D, t);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, filter);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, filter);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
  return t;
}

static GLuint upload(const Res& r, GLuint t) {
  if (!t) t = newTex(); else glBindTexture(GL_TEXTURE_2D, t);
  glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, r.w, r.h, 0, GL_RGBA, GL_UNSIGNED_BYTE, r.px.p.get());
  return t;
}

// ------------------------------------------------------------------ bitmap font
static const uint8_t kFont[224][16] = {   // GNU Unifont (OFL 1.1 / GPL+font exception) baked to 8x16, 1 bit/px, MSB = left; code points 32..255
  {0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00},   // 32
  {0x00,0x00,0x00,0x00,0x08,0x08,0x08,0x08,0x08,0x08,0x08,0x00,0x08,0x08,0x00,0x00},   // 33 '!'
  {0x00,0x00,0x22,0x22,0x22,0x22,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00},   // 34 '"'
  {0x00,0x00,0x00,0x00,0x12,0x12,0x12,0x7E,0x24,0x24,0x7E,0x48,0x48,0x48,0x00,0x00},   // 35 '#'
  {0x00,0x00,0x00,0x00,0x08,0x3E,0x49,0x48,0x38,0x0E,0x09,0x49,0x3E,0x08,0x00,0x00},   // 36 '$'
  {0x00,0x00,0x00,0x00,0x31,0x4A,0x4A,0x34,0x08,0x08,0x16,0x29,0x29,0x46,0x00,0x00},   // 37 '%'
  {0x00,0x00,0x00,0x00,0x1C,0x22,0x22,0x14,0x18,0x29,0x45,0x42,0x46,0x39,0x00,0x00},   // 38 '&'
  {0x00,0x00,0x08,0x08,0x08,0x08,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00},   // 39 '''
  {0x00,0x00,0x00,0x04,0x08,0x08,0x10,0x10,0x10,0x10,0x10,0x10,0x08,0x08,0x04,0x00},   // 40 '('
  {0x00,0x00,0x00,0x20,0x10,0x10,0x08,0x08,0x08,0x08,0x08,0x08,0x10,0x10,0x20,0x00},   // 41 ')'
  {0x00,0x00,0x00,0x00,0x00,0x00,0x08,0x49,0x2A,0x1C,0x2A,0x49,0x08,0x00,0x00,0x00},   // 42 '*'
  {0x00,0x00,0x00,0x00,0x00,0x00,0x08,0x08,0x08,0x7F,0x08,0x08,0x08,0x00,0x00,0x00},   // 43 '+'
  {0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x18,0x08,0x08,0x10},   // 44 ','
  {0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x3C,0x00,0x00,0x00,0x00,0x00,0x00},   // 45 '-'
  {0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x18,0x18,0x00,0x00},   // 46 '.'
  {0x00,0x00,0x00,0x00,0x02,0x02,0x04,0x08,0x08,0x10,0x10,0x20,0x40,0x40,0x00,0x00},   // 47 '/'
  {0x00,0x00,0x00,0x00,0x18,0x24,0x42,0x46,0x4A,0x52,0x62,0x42,0x24,0x18,0x00,0x00},   // 48 '0'
  {0x00,0x00,0x00,0x00,0x08,0x18,0x28,0x08,0x08,0x08,0x08,0x08,0x08,0x3E,0x00,0x00},   // 49 '1'
  {0x00,0x00,0x00,0x00,0x3C,0x42,0x42,0x02,0x0C,0x10,0x20,0x40,0x40,0x7E,0x00,0x00},   // 50 '2'
  {0x00,0x00,0x00,0x00,0x3C,0x42,0x42,0x02,0x1C,0x02,0x02,0x42,0x42,0x3C,0x00,0x00},   // 51 '3'
  {0x00,0x00,0x00,0x00,0x04,0x0C,0x14,0x24,0x44,0x44,0x7E,0x04,0x04,0x04,0x00,0x00},   // 52 '4'
  {0x00,0x00,0x00,0x00,0x7E,0x40,0x40,0x40,0x7C,0x02,0x02,0x02,0x42,0x3C,0x00,0x00},   // 53 '5'
  {0x00,0x00,0x00,0x00,0x1C,0x20,0x40,0x40,0x7C,0x42,0x42,0x42,0x42,0x3C,0x00,0x00},   // 54 '6'
  {0x00,0x00,0x00,0x00,0x7E,0x02,0x02,0x04,0x04,0x04,0x08,0x08,0x08,0x08,0x00,0x00},   // 55 '7'
  {0x00,0x00,0x00,0x00,0x3C,0x42,0x42,0x42,0x3C,0x42,0x42,0x42,0x42,0x3C,0x00,0x00},   // 56 '8'
  {0x00,0x00,0x00,0x00,0x3C,0x42,0x42,0x42,0x3E,0x02,0x02,0x02,0x04,0x38,0x00,0x00},   // 57 '9'
  {0x00,0x00,0x00,0x00,0x00,0x00,0x18,0x18,0x00,0x00,0x00,0x18,0x18,0x00,0x00,0x00},   // 58 ':'
  {0x00,0x00,0x00,0x00,0x00,0x00,0x18,0x18,0x00,0x00,0x00,0x18,0x08,0x08,0x10,0x00},   // 59 ';'
  {0x00,0x00,0x00,0x00,0x00,0x02,0x04,0x08,0x10,0x20,0x10,0x08,0x04,0x02,0x00,0x00},   // 60 '<'
  {0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x7E,0x00,0x00,0x00,0x7E,0x00,0x00,0x00,0x00},   // 61 '='
  {0x00,0x00,0x00,0x00,0x00,0x40,0x20,0x10,0x08,0x04,0x08,0x10,0x20,0x40,0x00,0x00},   // 62 '>'
  {0x00,0x00,0x00,0x00,0x3C,0x42,0x42,0x02,0x04,0x08,0x08,0x00,0x08,0x08,0x00,0x00},   // 63 '?'
  {0x00,0x00,0x00,0x00,0x1C,0x22,0x4A,0x56,0x52,0x52,0x52,0x4E,0x20,0x1E,0x00,0x00},   // 64 '@'
  {0x00,0x00,0x00,0x00,0x18,0x24,0x24,0x42,0x42,0x7E,0x42,0x42,0x42,0x42,0x00,0x00},   // 65 'A'
  {0x00,0x00,0x00,0x00,0x7C,0x42,0x42,0x42,0x7C,0x42,0x42,0x42,0x42,0x7C,0x00,0x00},   // 66 'B'
  {0x00,0x00,0x00,0x00,0x3C,0x42,0x42,0x40,0x40,0x40,0x40,0x42,0x42,0x3C,0x00,0x00},   // 67 'C'
  {0x00,0x00,0x00,0x00,0x78,0x44,0x42,0x42,0x42,0x42,0x42,0x42,0x44,0x78,0x00,0x00},   // 68 'D'
  {0x00,0x00,0x00,0x00,0x7E,0x40,0x40,0x40,0x7C,0x40,0x40,0x40,0x40,0x7E,0x00,0x00},   // 69 'E'
  {0x00,0x00,0x00,0x00,0x7E,0x40,0x40,0x40,0x7C,0x40,0x40,0x40,0x40,0x40,0x00,0x00},   // 70 'F'
  {0x00,0x00,0x00,0x00,0x3C,0x42,0x42,0x40,0x40,0x4E,0x42,0x42,0x46,0x3A,0x00,0x00},   // 71 'G'
  {0x00,0x00,0x00,0x00,0x42,0x42,0x42,0x42,0x7E,0x42,0x42,0x42,0x42,0x42,0x00,0x00},   // 72 'H'
  {0x00,0x00,0x00,0x00,0x3E,0x08,0x08,0x08,0x08,0x08,0x08,0x08,0x08,0x3E,0x00,0x00},   // 73 'I'
  {0x00,0x00,0x00,0x00,0x1F,0x04,0x04,0x04,0x04,0x04,0x04,0x44,0x44,0x38,0x00,0x00},   // 74 'J'
  {0x00,0x00,0x00,0x00,0x42,0x44,0x48,0x50,0x60,0x60,0x50,0x48,0x44,0x42,0x00,0x00},   // 75 'K'
  {0x00,0x00,0x00,0x00,0x40,0x40,0x40,0x40,0x40,0x40,0x40,0x40,0x40,0x7E,0x00,0x00},   // 76 'L'
  {0x00,0x00,0x00,0x00,0x42,0x42,0x66,0x66,0x5A,0x5A,0x42,0x42,0x42,0x42,0x00,0x00},   // 77 'M'
  {0x00,0x00,0x00,0x00,0x42,0x62,0x62,0x52,0x52,0x4A,0x4A,0x46,0x46,0x42,0x00,0x00},   // 78 'N'
  {0x00,0x00,0x00,0x00,0x3C,0x42,0x42,0x42,0x42,0x42,0x42,0x42,0x42,0x3C,0x00,0x00},   // 79 'O'
  {0x00,0x00,0x00,0x00,0x7C,0x42,0x42,0x42,0x7C,0x40,0x40,0x40,0x40,0x40,0x00,0x00},   // 80 'P'
  {0x00,0x00,0x00,0x00,0x3C,0x42,0x42,0x42,0x42,0x42,0x42,0x5A,0x66,0x3C,0x03,0x00},   // 81 'Q'
  {0x00,0x00,0x00,0x00,0x7C,0x42,0x42,0x42,0x7C,0x48,0x44,0x44,0x42,0x42,0x00,0x00},   // 82 'R'
  {0x00,0x00,0x00,0x00,0x3C,0x42,0x42,0x40,0x30,0x0C,0x02,0x42,0x42,0x3C,0x00,0x00},   // 83 'S'
  {0x00,0x00,0x00,0x00,0x7F,0x08,0x08,0x08,0x08,0x08,0x08,0x08,0x08,0x08,0x00,0x00},   // 84 'T'
  {0x00,0x00,0x00,0x00,0x42,0x42,0x42,0x42,0x42,0x42,0x42,0x42,0x42,0x3C,0x00,0x00},   // 85 'U'
  {0x00,0x00,0x00,0x00,0x41,0x41,0x41,0x22,0x22,0x22,0x14,0x14,0x08,0x08,0x00,0x00},   // 86 'V'
  {0x00,0x00,0x00,0x00,0x42,0x42,0x42,0x42,0x5A,0x5A,0x66,0x66,0x42,0x42,0x00,0x00},   // 87 'W'
  {0x00,0x00,0x00,0x00,0x42,0x42,0x24,0x24,0x18,0x18,0x24,0x24,0x42,0x42,0x00,0x00},   // 88 'X'
  {0x00,0x00,0x00,0x00,0x41,0x41,0x22,0x22,0x14,0x08,0x08,0x08,0x08,0x08,0x00,0x00},   // 89 'Y'
  {0x00,0x00,0x00,0x00,0x7E,0x02,0x02,0x04,0x08,0x10,0x20,0x40,0x40,0x7E,0x00,0x00},   // 90 'Z'
  {0x00,0x00,0x00,0x0E,0x08,0x08,0x08,0x08,0x08,0x08,0x08,0x08,0x08,0x08,0x0E,0x00},   // 91 '['
  {0x00,0x00,0x00,0x00,0x40,0x40,0x20,0x10,0x10,0x08,0x08,0x04,0x02,0x02,0x00,0x00},   // 92 '\'
  {0x00,0x00,0x00,0x70,0x10,0x10,0x10,0x10,0x10,0x10,0x10,0x10,0x10,0x10,0x70,0x00},   // 93 ']'
  {0x00,0x00,0x18,0x24,0x42,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00},   // 94 '^'
  {0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x7F,0x00},   // 95 '_'
  {0x00,0x20,0x10,0x08,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00},   // 96 '`'
  {0x00,0x00,0x00,0x00,0x00,0x00,0x3C,0x42,0x02,0x3E,0x42,0x42,0x46,0x3A,0x00,0x00},   // 97 'a'
  {0x00,0x00,0x00,0x40,0x40,0x40,0x5C,0x62,0x42,0x42,0x42,0x42,0x62,0x5C,0x00,0x00},   // 98 'b'
  {0x00,0x00,0x00,0x00,0x00,0x00,0x3C,0x42,0x40,0x40,0x40,0x40,0x42,0x3C,0x00,0x00},   // 99 'c'
  {0x00,0x00,0x00,0x02,0x02,0x02,0x3A,0x46,0x42,0x42,0x42,0x42,0x46,0x3A,0x00,0x00},   // 100 'd'
  {0x00,0x00,0x00,0x00,0x00,0x00,0x3C,0x42,0x42,0x7E,0x40,0x40,0x42,0x3C,0x00,0x00},   // 101 'e'
  {0x00,0x00,0x00,0x0C,0x10,0x10,0x10,0x7C,0x10,0x10,0x10,0x10,0x10,0x10,0x00,0x00},   // 102 'f'
  {0x00,0x00,0x00,0x00,0x00,0x02,0x3A,0x44,0x44,0x44,0x38,0x20,0x3C,0x42,0x42,0x3C},   // 103 'g'
  {0x00,0x00,0x00,0x40,0x40,0x40,0x5C,0x62,0x42,0x42,0x42,0x42,0x42,0x42,0x00,0x00},   // 104 'h'
  {0x00,0x00,0x00,0x08,0x08,0x00,0x18,0x08,0x08,0x08,0x08,0x08,0x08,0x3E,0x00,0x00},   // 105 'i'
  {0x00,0x00,0x00,0x04,0x04,0x00,0x0C,0x04,0x04,0x04,0x04,0x04,0x04,0x04,0x48,0x30},   // 106 'j'
  {0x00,0x00,0x00,0x40,0x40,0x40,0x44,0x48,0x50,0x60,0x50,0x48,0x44,0x42,0x00,0x00},   // 107 'k'
  {0x00,0x00,0x00,0x18,0x08,0x08,0x08,0x08,0x08,0x08,0x08,0x08,0x08,0x3E,0x00,0x00},   // 108 'l'
  {0x00,0x00,0x00,0x00,0x00,0x00,0x76,0x49,0x49,0x49,0x49,0x49,0x49,0x49,0x00,0x00},   // 109 'm'
  {0x00,0x00,0x00,0x00,0x00,0x00,0x5C,0x62,0x42,0x42,0x42,0x42,0x42,0x42,0x00,0x00},   // 110 'n'
  {0x00,0x00,0x00,0x00,0x00,0x00,0x3C,0x42,0x42,0x42,0x42,0x42,0x42,0x3C,0x00,0x00},   // 111 'o'
  {0x00,0x00,0x00,0x00,0x00,0x00,0x5C,0x62,0x42,0x42,0x42,0x42,0x62,0x5C,0x40,0x40},   // 112 'p'
  {0x00,0x00,0x00,0x00,0x00,0x00,0x3A,0x46,0x42,0x42,0x42,0x42,0x46,0x3A,0x02,0x02},   // 113 'q'
  {0x00,0x00,0x00,0x00,0x00,0x00,0x5C,0x62,0x42,0x40,0x40,0x40,0x40,0x40,0x00,0x00},   // 114 'r'
  {0x00,0x00,0x00,0x00,0x00,0x00,0x3C,0x42,0x40,0x30,0x0C,0x02,0x42,0x3C,0x00,0x00},   // 115 's'
  {0x00,0x00,0x00,0x00,0x10,0x10,0x10,0x7C,0x10,0x10,0x10,0x10,0x10,0x0C,0x00,0x00},   // 116 't'
  {0x00,0x00,0x00,0x00,0x00,0x00,0x42,0x42,0x42,0x42,0x42,0x42,0x46,0x3A,0x00,0x00},   // 117 'u'
  {0x00,0x00,0x00,0x00,0x00,0x00,0x42,0x42,0x42,0x24,0x24,0x24,0x18,0x18,0x00,0x00},   // 118 'v'
  {0x00,0x00,0x00,0x00,0x00,0x00,0x41,0x49,0x49,0x49,0x49,0x49,0x49,0x36,0x00,0x00},   // 119 'w'
  {0x00,0x00,0x00,0x00,0x00,0x00,0x42,0x42,0x24,0x18,0x18,0x24,0x42,0x42,0x00,0x00},   // 120 'x'
  {0x00,0x00,0x00,0x00,0x00,0x00,0x42,0x42,0x42,0x42,0x42,0x26,0x1A,0x02,0x02,0x3C},   // 121 'y'
  {0x00,0x00,0x00,0x00,0x00,0x00,0x7E,0x02,0x04,0x08,0x10,0x20,0x40,0x7E,0x00,0x00},   // 122 'z'
  {0x00,0x00,0x00,0x0C,0x10,0x10,0x08,0x08,0x10,0x20,0x10,0x08,0x08,0x10,0x10,0x0C},   // 123 '{'
  {0x00,0x00,0x08,0x08,0x08,0x08,0x08,0x08,0x08,0x08,0x08,0x08,0x08,0x08,0x08,0x08},   // 124 '|'
  {0x00,0x00,0x00,0x30,0x08,0x08,0x10,0x10,0x08,0x04,0x08,0x10,0x10,0x08,0x08,0x30},   // 125 '}'
  {0x00,0x00,0x00,0x31,0x49,0x46,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00},   // 126 '~'
  {0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00},   // 127
  {0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00},   // 128
  {0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00},   // 129
  {0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00},   // 130
  {0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00},   // 131
  {0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00},   // 132
  {0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00},   // 133
  {0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00},   // 134
  {0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00},   // 135
  {0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00},   // 136
  {0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00},   // 137
  {0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00},   // 138
  {0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00},   // 139
  {0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00},   // 140
  {0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00},   // 141
  {0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00},   // 142
  {0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00},   // 143
  {0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00},   // 144
  {0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00},   // 145
  {0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00},   // 146
  {0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00},   // 147
  {0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00},   // 148
  {0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00},   // 149
  {0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00},   // 150
  {0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00},   // 151
  {0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00},   // 152
  {0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00},   // 153
  {0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00},   // 154
  {0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00},   // 155
  {0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00},   // 156
  {0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00},   // 157
  {0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00},   // 158
  {0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00},   // 159
  {0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00},   // 160
  {0x00,0x00,0x00,0x00,0x08,0x08,0x00,0x08,0x08,0x08,0x08,0x08,0x08,0x08,0x00,0x00},   // 161
  {0x00,0x00,0x00,0x00,0x08,0x08,0x3E,0x49,0x48,0x48,0x49,0x3E,0x08,0x08,0x00,0x00},   // 162
  {0x00,0x00,0x00,0x00,0x0E,0x10,0x10,0x10,0x7C,0x10,0x10,0x10,0x3E,0x61,0x00,0x00},   // 163
  {0x00,0x00,0x00,0x00,0x00,0x42,0x3C,0x24,0x42,0x42,0x24,0x3C,0x42,0x00,0x00,0x00},   // 164
  {0x00,0x00,0x00,0x00,0x41,0x22,0x14,0x08,0x7F,0x08,0x7F,0x08,0x08,0x08,0x00,0x00},   // 165
  {0x00,0x00,0x00,0x00,0x08,0x08,0x08,0x08,0x00,0x00,0x08,0x08,0x08,0x08,0x00,0x00},   // 166
  {0x00,0x00,0x00,0x00,0x3C,0x42,0x40,0x3C,0x42,0x42,0x3C,0x02,0x42,0x3C,0x00,0x00},   // 167
  {0x24,0x24,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00},   // 168
  {0x00,0x00,0x00,0x00,0x3C,0x42,0x99,0xA5,0xA1,0xA1,0xA5,0x99,0x42,0x3C,0x00,0x00},   // 169
  {0x00,0x00,0x1C,0x02,0x1E,0x22,0x1E,0x00,0x3E,0x00,0x00,0x00,0x00,0x00,0x00,0x00},   // 170
  {0x00,0x00,0x00,0x00,0x00,0x12,0x12,0x24,0x24,0x48,0x24,0x24,0x12,0x12,0x00,0x00},   // 171
  {0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x7E,0x02,0x02,0x02,0x00,0x00},   // 172
  {0xAA,0x00,0x80,0x3A,0xC2,0x33,0x8A,0x72,0x80,0x00,0x80,0x03,0x80,0x00,0x80,0x55},   // 173
  {0x00,0x00,0x00,0x00,0x3C,0x42,0xB9,0xA5,0xA5,0xB9,0xA9,0xA5,0x42,0x3C,0x00,0x00},   // 174
  {0x00,0x00,0x7E,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00},   // 175
  {0x00,0x00,0x00,0x00,0x18,0x24,0x24,0x18,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00},   // 176
  {0x00,0x00,0x00,0x00,0x08,0x08,0x08,0x7F,0x08,0x08,0x08,0x00,0x7F,0x00,0x00,0x00},   // 177
  {0x00,0x00,0x00,0x38,0x44,0x04,0x18,0x20,0x40,0x7C,0x00,0x00,0x00,0x00,0x00,0x00},   // 178
  {0x00,0x00,0x00,0x38,0x44,0x04,0x38,0x04,0x44,0x38,0x00,0x00,0x00,0x00,0x00,0x00},   // 179
  {0x00,0x04,0x08,0x10,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00},   // 180
  {0x00,0x00,0x00,0x00,0x00,0x00,0x42,0x42,0x42,0x42,0x42,0x42,0x66,0x59,0x40,0x80},   // 181
  {0x00,0x00,0x00,0x00,0x3F,0x7A,0x7A,0x7A,0x3A,0x0A,0x0A,0x0A,0x0A,0x0A,0x0A,0x00},   // 182
  {0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x18,0x18,0x00,0x00,0x00,0x00,0x00,0x00},   // 183
  {0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x08,0x30},   // 184
  {0x00,0x00,0x00,0x10,0x30,0x50,0x10,0x10,0x10,0x7C,0x00,0x00,0x00,0x00,0x00,0x00},   // 185
  {0x00,0x00,0x1C,0x22,0x22,0x22,0x1C,0x00,0x3E,0x00,0x00,0x00,0x00,0x00,0x00,0x00},   // 186
  {0x00,0x00,0x00,0x00,0x00,0x48,0x48,0x24,0x24,0x12,0x24,0x24,0x48,0x48,0x00,0x00},   // 187
  {0x00,0x00,0x00,0x00,0x22,0x62,0x24,0x28,0x28,0x12,0x16,0x2A,0x4E,0x42,0x00,0x00},   // 188
  {0x00,0x00,0x00,0x00,0x22,0x62,0x24,0x28,0x28,0x14,0x1A,0x22,0x44,0x4E,0x00,0x00},   // 189
  {0x00,0x00,0x00,0x00,0x62,0x12,0x24,0x18,0x68,0x12,0x16,0x2A,0x4E,0x42,0x00,0x00},   // 190
  {0x00,0x00,0x00,0x00,0x10,0x10,0x00,0x10,0x10,0x20,0x40,0x42,0x42,0x3C,0x00,0x00},   // 191
  {0x30,0x0C,0x00,0x00,0x18,0x24,0x24,0x42,0x42,0x7E,0x42,0x42,0x42,0x42,0x00,0x00},   // 192
  {0x0C,0x30,0x00,0x00,0x18,0x24,0x24,0x42,0x42,0x7E,0x42,0x42,0x42,0x42,0x00,0x00},   // 193
  {0x18,0x24,0x00,0x00,0x18,0x24,0x24,0x42,0x42,0x7E,0x42,0x42,0x42,0x42,0x00,0x00},   // 194
  {0x32,0x4C,0x00,0x00,0x18,0x24,0x24,0x42,0x42,0x7E,0x42,0x42,0x42,0x42,0x00,0x00},   // 195
  {0x24,0x24,0x00,0x00,0x18,0x24,0x24,0x42,0x42,0x7E,0x42,0x42,0x42,0x42,0x00,0x00},   // 196
  {0x18,0x24,0x18,0x00,0x18,0x24,0x24,0x42,0x42,0x7E,0x42,0x42,0x42,0x42,0x00,0x00},   // 197
  {0x00,0x00,0x00,0x00,0x1F,0x28,0x48,0x48,0x7F,0x48,0x48,0x48,0x48,0x4F,0x00,0x00},   // 198
  {0x00,0x00,0x00,0x00,0x3C,0x42,0x42,0x40,0x40,0x40,0x40,0x42,0x42,0x3C,0x08,0x30},   // 199
  {0x30,0x0C,0x00,0x00,0x7E,0x40,0x40,0x40,0x7C,0x40,0x40,0x40,0x40,0x7E,0x00,0x00},   // 200
  {0x0C,0x30,0x00,0x00,0x7E,0x40,0x40,0x40,0x7C,0x40,0x40,0x40,0x40,0x7E,0x00,0x00},   // 201
  {0x18,0x24,0x00,0x00,0x7E,0x40,0x40,0x40,0x7C,0x40,0x40,0x40,0x40,0x7E,0x00,0x00},   // 202
  {0x24,0x24,0x00,0x00,0x7E,0x40,0x40,0x40,0x7C,0x40,0x40,0x40,0x40,0x7E,0x00,0x00},   // 203
  {0x18,0x06,0x00,0x00,0x3E,0x08,0x08,0x08,0x08,0x08,0x08,0x08,0x08,0x3E,0x00,0x00},   // 204
  {0x0C,0x30,0x00,0x00,0x3E,0x08,0x08,0x08,0x08,0x08,0x08,0x08,0x08,0x3E,0x00,0x00},   // 205
  {0x18,0x24,0x00,0x00,0x3E,0x08,0x08,0x08,0x08,0x08,0x08,0x08,0x08,0x3E,0x00,0x00},   // 206
  {0x24,0x24,0x00,0x00,0x3E,0x08,0x08,0x08,0x08,0x08,0x08,0x08,0x08,0x3E,0x00,0x00},   // 207
  {0x00,0x00,0x00,0x00,0x78,0x44,0x42,0x42,0xF2,0x42,0x42,0x42,0x44,0x78,0x00,0x00},   // 208
  {0x32,0x4C,0x00,0x00,0x42,0x62,0x62,0x52,0x52,0x4A,0x4A,0x46,0x46,0x42,0x00,0x00},   // 209
  {0x30,0x0C,0x00,0x00,0x3C,0x42,0x42,0x42,0x42,0x42,0x42,0x42,0x42,0x3C,0x00,0x00},   // 210
  {0x0C,0x30,0x00,0x00,0x3C,0x42,0x42,0x42,0x42,0x42,0x42,0x42,0x42,0x3C,0x00,0x00},   // 211
  {0x18,0x24,0x00,0x00,0x3C,0x42,0x42,0x42,0x42,0x42,0x42,0x42,0x42,0x3C,0x00,0x00},   // 212
  {0x32,0x4C,0x00,0x00,0x3C,0x42,0x42,0x42,0x42,0x42,0x42,0x42,0x42,0x3C,0x00,0x00},   // 213
  {0x24,0x24,0x00,0x00,0x3C,0x42,0x42,0x42,0x42,0x42,0x42,0x42,0x42,0x3C,0x00,0x00},   // 214
  {0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x42,0x24,0x18,0x24,0x42,0x00,0x00,0x00,0x00},   // 215
  {0x00,0x00,0x00,0x02,0x3A,0x44,0x46,0x4A,0x4A,0x52,0x52,0x62,0x22,0x5C,0x40,0x00},   // 216
  {0x30,0x0C,0x00,0x00,0x42,0x42,0x42,0x42,0x42,0x42,0x42,0x42,0x42,0x3C,0x00,0x00},   // 217
  {0x0C,0x30,0x00,0x00,0x42,0x42,0x42,0x42,0x42,0x42,0x42,0x42,0x42,0x3C,0x00,0x00},   // 218
  {0x18,0x24,0x00,0x00,0x42,0x42,0x42,0x42,0x42,0x42,0x42,0x42,0x42,0x3C,0x00,0x00},   // 219
  {0x24,0x24,0x00,0x00,0x42,0x42,0x42,0x42,0x42,0x42,0x42,0x42,0x42,0x3C,0x00,0x00},   // 220
  {0x0C,0x30,0x00,0x00,0x41,0x41,0x22,0x22,0x14,0x08,0x08,0x08,0x08,0x08,0x00,0x00},   // 221
  {0x00,0x00,0x00,0x40,0x40,0x78,0x44,0x42,0x42,0x44,0x78,0x40,0x40,0x40,0x00,0x00},   // 222
  {0x00,0x00,0x00,0x00,0x38,0x44,0x44,0x48,0x58,0x44,0x42,0x42,0x52,0x4C,0x00,0x00},   // 223
  {0x00,0x00,0x30,0x0C,0x00,0x00,0x3C,0x42,0x02,0x3E,0x42,0x42,0x46,0x3A,0x00,0x00},   // 224
  {0x00,0x00,0x0C,0x30,0x00,0x00,0x3C,0x42,0x02,0x3E,0x42,0x42,0x46,0x3A,0x00,0x00},   // 225
  {0x00,0x00,0x18,0x24,0x00,0x00,0x3C,0x42,0x02,0x3E,0x42,0x42,0x46,0x3A,0x00,0x00},   // 226
  {0x00,0x00,0x32,0x4C,0x00,0x00,0x3C,0x42,0x02,0x3E,0x42,0x42,0x46,0x3A,0x00,0x00},   // 227
  {0x00,0x00,0x24,0x24,0x00,0x00,0x3C,0x42,0x02,0x3E,0x42,0x42,0x46,0x3A,0x00,0x00},   // 228
  {0x00,0x18,0x24,0x18,0x00,0x00,0x3C,0x42,0x02,0x3E,0x42,0x42,0x46,0x3A,0x00,0x00},   // 229
  {0x00,0x00,0x00,0x00,0x00,0x00,0x3E,0x49,0x09,0x3F,0x48,0x48,0x49,0x3E,0x00,0x00},   // 230
  {0x00,0x00,0x00,0x00,0x00,0x00,0x3C,0x42,0x40,0x40,0x40,0x40,0x42,0x3C,0x08,0x30},   // 231
  {0x00,0x00,0x30,0x0C,0x00,0x00,0x3C,0x42,0x42,0x7E,0x40,0x40,0x42,0x3C,0x00,0x00},   // 232
  {0x00,0x00,0x0C,0x30,0x00,0x00,0x3C,0x42,0x42,0x7E,0x40,0x40,0x42,0x3C,0x00,0x00},   // 233
  {0x00,0x00,0x18,0x24,0x00,0x00,0x3C,0x42,0x42,0x7E,0x40,0x40,0x42,0x3C,0x00,0x00},   // 234
  {0x00,0x00,0x24,0x24,0x00,0x00,0x3C,0x42,0x42,0x7E,0x40,0x40,0x42,0x3C,0x00,0x00},   // 235
  {0x00,0x00,0x30,0x0C,0x00,0x00,0x18,0x08,0x08,0x08,0x08,0x08,0x08,0x3E,0x00,0x00},   // 236
  {0x00,0x00,0x0C,0x30,0x00,0x00,0x18,0x08,0x08,0x08,0x08,0x08,0x08,0x3E,0x00,0x00},   // 237
  {0x00,0x00,0x18,0x24,0x00,0x00,0x18,0x08,0x08,0x08,0x08,0x08,0x08,0x3E,0x00,0x00},   // 238
  {0x00,0x00,0x24,0x24,0x00,0x00,0x18,0x08,0x08,0x08,0x08,0x08,0x08,0x3E,0x00,0x00},   // 239
  {0x00,0x00,0x32,0x0C,0x14,0x22,0x02,0x3E,0x42,0x42,0x42,0x42,0x42,0x3C,0x00,0x00},   // 240
  {0x00,0x00,0x32,0x4C,0x00,0x00,0x5C,0x62,0x42,0x42,0x42,0x42,0x42,0x42,0x00,0x00},   // 241
  {0x00,0x00,0x30,0x0C,0x00,0x00,0x3C,0x42,0x42,0x42,0x42,0x42,0x42,0x3C,0x00,0x00},   // 242
  {0x00,0x00,0x0C,0x30,0x00,0x00,0x3C,0x42,0x42,0x42,0x42,0x42,0x42,0x3C,0x00,0x00},   // 243
  {0x00,0x00,0x18,0x24,0x00,0x00,0x3C,0x42,0x42,0x42,0x42,0x42,0x42,0x3C,0x00,0x00},   // 244
  {0x00,0x00,0x32,0x4C,0x00,0x00,0x3C,0x42,0x42,0x42,0x42,0x42,0x42,0x3C,0x00,0x00},   // 245
  {0x00,0x00,0x24,0x24,0x00,0x00,0x3C,0x42,0x42,0x42,0x42,0x42,0x42,0x3C,0x00,0x00},   // 246
  {0x00,0x00,0x00,0x00,0x00,0x00,0x18,0x00,0x00,0x7E,0x00,0x00,0x18,0x00,0x00,0x00},   // 247
  {0x00,0x00,0x00,0x00,0x00,0x02,0x3C,0x46,0x4A,0x4A,0x52,0x52,0x62,0x3C,0x40,0x00},   // 248
  {0x00,0x00,0x30,0x0C,0x00,0x00,0x42,0x42,0x42,0x42,0x42,0x42,0x46,0x3A,0x00,0x00},   // 249
  {0x00,0x00,0x0C,0x30,0x00,0x00,0x42,0x42,0x42,0x42,0x42,0x42,0x46,0x3A,0x00,0x00},   // 250
  {0x00,0x00,0x18,0x24,0x00,0x00,0x42,0x42,0x42,0x42,0x42,0x42,0x46,0x3A,0x00,0x00},   // 251
  {0x00,0x00,0x24,0x24,0x00,0x00,0x42,0x42,0x42,0x42,0x42,0x42,0x46,0x3A,0x00,0x00},   // 252
  {0x00,0x00,0x0C,0x30,0x00,0x00,0x42,0x42,0x42,0x42,0x42,0x26,0x1A,0x02,0x02,0x3C},   // 253
  {0x00,0x00,0x00,0x40,0x40,0x40,0x5C,0x62,0x42,0x42,0x42,0x42,0x62,0x5C,0x40,0x40},   // 254
  {0x00,0x00,0x24,0x24,0x00,0x00,0x42,0x42,0x42,0x42,0x42,0x26,0x1A,0x02,0x02,0x3C},   // 255
};

static const int kMaxGlyph = 2048;           // glyphs per frame
static float tv[kMaxGlyph * 6 * 4];          // x, y, u, v per vertex
static int tvN;                              // vertices queued this frame

static int fscale(float dpUnits) { return std::max(1, (int) lroundf(dpUnits * dp / 16.f)); }

// Queue a string (UTF-8 in, Latin-1 out, anything else '?') at pixel-snapped x,y, drawn at an integer multiple of 8x16.
// Returns the width in pixels. Nothing is allocated; flushText() draws everything queued in one call.
static float textRun(const char* s, float x, float y, int sc, int maxChars) {
  x = roundf(x);
  y = roundf(y);
  const float x0 = x, gw = 8.f * sc, gh = 16.f * sc;
  const unsigned char* p = (const unsigned char*) s;
  int n = 0;
  while (*p && n < maxChars && tvN + 6 <= kMaxGlyph * 6) {
    uint32_t c = *p++;
    if (c >= 0x80) {
      if (c < 0xC0) {
        c = '?';
      } else {
        int extra = c >= 0xF0 ? 3 : c >= 0xE0 ? 2 : 1;
        c &= (0x3Fu >> extra);
        while (extra-- > 0 && (*p & 0xC0) == 0x80) c = (c << 6) | (*p++ & 0x3F);
      }
    }
    if (c < 32 || c > 255 || (c >= 127 && c < 160)) c = '?';
    if (c != ' ') {
      const int i = (int) c - 32;
      const float u0 = (i & 31) / 32.f, u1 = ((i & 31) + 1) / 32.f, v0 = (i >> 5) / 7.f, v1 = ((i >> 5) + 1) / 7.f;
      const float xs[4] = {x, x + gw, x, x + gw};
      const float ys[4] = {y, y, y + gh, y + gh};
      const float us[4] = {u0, u1, u0, u1};
      const float vs[4] = {v0, v0, v1, v1};
      static const int order[6] = {0, 1, 2, 1, 3, 2};
      for (int k = 0; k < 6; k++) {
        float* o = tv + tvN * 4;
        o[0] = xs[order[k]]; o[1] = ys[order[k]]; o[2] = us[order[k]]; o[3] = vs[order[k]];
        tvN++;
      }
    }
    x += gw;
    n++;
  }
  return x - x0;
}

static void flushText() {
  if (!tvN) return;
  glUseProgram(tprog);
  glUniform2f(tScr, (float) curW, (float) curH);
  glBindTexture(GL_TEXTURE_2D, fontTex);
  glBindVertexArray(tvao);
  glBindBuffer(GL_ARRAY_BUFFER, tvbo);
  glBufferData(GL_ARRAY_BUFFER, (GLsizeiptr) tvN * 16, tv, GL_STREAM_DRAW);
  glEnable(GL_BLEND);
  glDrawArrays(GL_TRIANGLES, 0, tvN);
  glDisable(GL_BLEND);
  glBindVertexArray(0);
  glUseProgram(prog);
  tvN = 0;
}

static void initGL() {
  prog = mkProg(VS, FS);
  glUseProgram(prog);
  uRect = glGetUniformLocation(prog, "uRect");
  uUV = glGetUniformLocation(prog, "uUV");
  uScr = glGetUniformLocation(prog, "uScr");
  glUniform1i(glGetUniformLocation(prog, "uTex"), 0);
  tprog = mkProg(TVS, TFS);
  tScr = glGetUniformLocation(tprog, "uScr");
  glUseProgram(tprog);
  glUniform1i(glGetUniformLocation(tprog, "uTex"), 0);
  glUseProgram(prog);
  glBlendFunc(GL_ONE, GL_ONE_MINUS_SRC_ALPHA);

  grayTex = newTex();
  const uint8_t g[4] = {42, 42, 42, 255};
  glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 1, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, g);

  auto solid = [](uint8_t r, uint8_t gr, uint8_t b) {
    GLuint t = newTex();
    const uint8_t c[4] = {r, gr, b, 255};
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 1, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, c);
    return t;
  };
  offTex = solid(95, 95, 95);
  onTex = solid(48, 164, 92);
  knobTex = solid(240, 240, 240);

  static uint8_t atlas[112 * 256];   // 32 x 7 cells of 8x16, 1 bit -> 8 bit
  for (int i = 0; i < 224; i++)
    for (int y = 0; y < 16; y++)
      for (int x = 0; x < 8; x++)
        atlas[((i >> 5) * 16 + y) * 256 + (i & 31) * 8 + x] = (kFont[i][y] >> (7 - x)) & 1 ? 255 : 0;
  fontTex = newTex(GL_NEAREST);
  glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
  glTexImage2D(GL_TEXTURE_2D, 0, GL_R8, 256, 112, 0, GL_RED, GL_UNSIGNED_BYTE, atlas);
  glPixelStorei(GL_UNPACK_ALIGNMENT, 4);

  glGenVertexArrays(1, &tvao);
  glGenBuffers(1, &tvbo);
  glBindVertexArray(tvao);
  glBindBuffer(GL_ARRAY_BUFFER, tvbo);
  glEnableVertexAttribArray(0);
  glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 16, (const void*) 0);
  glEnableVertexAttribArray(1);
  glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, 16, (const void*) 8);
  glBindVertexArray(0);

  GLint mt = 0;
  glGetIntegerv(GL_MAX_TEXTURE_SIZE, &mt);
  if (mt > 0 && mt < hiCap) hiCap = mt;
}

static void quad(float x, float y, float w, float h, float u0 = 0, float v0 = 0, float u1 = 1, float v1 = 1) {
  glUniform4f(uRect, x, y, w, h);
  glUniform4f(uUV, u0, v0, u1, v1);
  glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
}

static void drawTex(GLuint t, float x, float y, float w, float h) {
  glBindTexture(GL_TEXTURE_2D, t);
  quad(x, y, w, h);
}

// ------------------------------------------------------------------ upload thread
static std::atomic<bool> viewerTouch{false};   // finger down on a photo
static void processUp(Res& r, std::vector<Rdy>& out) {
  Rdy o{r.idx, r.pos, r.epoch, r.full, r.hi, 0, r.w, r.h};
  const double u1 = nowMs();
  if (r.w > 0) o.t = upload(r, 0);
  if (r.hi && o.t) {   // mipmaps: the big texture can be drawn small without shimmer
    glGenerateMipmap(GL_TEXTURE_2D);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
    hiUpMs = (int) (nowMs() - u1);
  }
  out.push_back(o);
  r.px.p.reset();
  r.px.n = 0;
}

static void trashTex(GLuint t) {
  if (!t) return;
  if (upState == 1) {
    { std::lock_guard<std::mutex> lk(mu); trash.push_back(t); }
    cvUp.notify_one();
  } else {
    glDeleteTextures(1, &t);
  }
}

static void uploader() {
  if (!eglMakeCurrent(dpy, pb, pb, ctx2)) { upState = 2; return; }
  upState = 1;
  std::vector<Res> batch;
  std::vector<Rdy> out;
  std::vector<GLuint> tr;
  for (;;) {
    {
      std::unique_lock<std::mutex> lk(mu);
      cvUp.wait(lk, [] { return quitting || !done.empty() || !trash.empty(); });
      if (quitting) return;
      while (!done.empty() && batch.size() < 8) { batch.push_back(std::move(done.front())); done.pop_front(); }
      tr.swap(trash);
    }
    cv.notify_all();   // workers may be waiting for room in `done`
    if (!tr.empty()) { glDeleteTextures((GLsizei) tr.size(), tr.data()); tr.clear(); }
    double u0 = nowMs();
    size_t nb = batch.size();
    for (Res& r : batch) {
      while (r.hi && viewerTouch && !quitting) usleep(4000);   // the big upload stalls the GPU: never during a gesture
      processUp(r, out);
    }
    batch.clear();
    if (!out.empty()) {
      // Contents must be visible to the main context before it draws them. A fence the main thread polls does that
      // without parking this thread in glFinish (which also serialised every batch behind the GPU).
      GLsync fence = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
      if (fence) glFlush(); else glFinish();
      upN += (int64_t) nb; upUs += (int64_t) ((nowMs() - u0) * 1000);   // submission time only; the GPU copy is no longer waited for here
      { std::lock_guard<std::mutex> lk(mu); ready.push_back(RdyBatch{std::move(out), fence}); }
      out.clear();
      ALooper_wake(mainLooper);
    }
  }
}

// ------------------------------------------------------------------ EGL
static void onRefresh(int64_t periodNs, void*) { if (periodNs > 0) panelHz = 1e9 / (double) periodNs; }

static void initWindow(ANativeWindow* w) {
  if (dpy == EGL_NO_DISPLAY) {
    dpy = eglGetDisplay(EGL_DEFAULT_DISPLAY);
    eglInitialize(dpy, nullptr, nullptr);
    const EGLint ca[] = {EGL_RENDERABLE_TYPE, EGL_OPENGL_ES3_BIT, EGL_SURFACE_TYPE, EGL_WINDOW_BIT | EGL_PBUFFER_BIT,
                         EGL_RED_SIZE, 8, EGL_GREEN_SIZE, 8, EGL_BLUE_SIZE, 8, EGL_NONE};
    EGLint n = 0;
    eglChooseConfig(dpy, ca, &cfg, 1, &n);
    const EGLint xa[] = {EGL_CONTEXT_CLIENT_VERSION, 3, EGL_NONE};
    ctx = eglCreateContext(dpy, cfg, EGL_NO_CONTEXT, xa);
    ctx2 = eglCreateContext(dpy, cfg, ctx, xa);   // shared: textures uploaded off the main thread
    const EGLint pa[] = {EGL_WIDTH, 1, EGL_HEIGHT, 1, EGL_NONE};
    pb = eglCreatePbufferSurface(dpy, cfg, pa);
    if (ctx2 != EGL_NO_CONTEXT && pb != EGL_NO_SURFACE) upT = std::thread(uploader);
    else upState = 2;
  }
  ANativeWindow_setFrameRate(w, kTargetHz, ANATIVEWINDOW_FRAME_RATE_COMPATIBILITY_DEFAULT);
  surf = eglCreateWindowSurface(dpy, cfg, w, nullptr);
  eglMakeCurrent(dpy, surf, surf, ctx);
  eglSwapInterval(dpy, 1);
  if (!prog) initGL();
}

static void termWindow() {
  if (surf != EGL_NO_SURFACE) {
    eglMakeCurrent(dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, ctx);   // keep the context (and textures)
    eglDestroySurface(dpy, surf);
    surf = EGL_NO_SURFACE;
  }
}

// ------------------------------------------------------------------ decode workers
// Composites premultiplied RGBA over a gray checkerboard, in place. Done at decode time, so the JPEG cache keeps it.
static void checkerboard(uint8_t* px, int w, int h, size_t stride) {
  const int cell = std::max(1, (int) lroundf(std::min(w, h) / 24.f));   // relative to the image: same look in grid and viewer
  for (int y = 0; y < h; y++) {
    uint8_t* p = px + y * stride;
    for (int x = 0; x < w; x++, p += 4) {
      const int a = p[3];
      if (a == 255) continue;
      const int bg = ((((x / cell) + (y / cell)) & 1 ? 150 : 110) * (255 - a) + 127) / 255;
      p[0] = (uint8_t) std::min(255, p[0] + bg);
      p[1] = (uint8_t) std::min(255, p[1] + bg);
      p[2] = (uint8_t) std::min(255, p[2] + bg);
      p[3] = 255;
    }
  }
}

static bool decodeFile(const char* path, uint8_t mode, bool thumb, int maxW, int maxH, Res& r) {
  int fd = open(path, O_RDONLY | O_CLOEXEC);
  if (fd < 0) return false;
  AImageDecoder* d = nullptr;
  bool ok = false;
  if (AImageDecoder_createFromFd(fd, &d) == ANDROID_IMAGE_DECODER_SUCCESS) {
    const AImageDecoderHeaderInfo* hi = AImageDecoder_getHeaderInfo(d);
    int w = AImageDecoderHeaderInfo_getWidth(hi), h = AImageDecoderHeaderInfo_getHeight(hi);
    // The default output can be RGBA_F16, RGBA_1010102 or A_8 (HDR/10-bit, 16-bit PNG, grayscale). Everything
    // downstream (GL upload, cache encoder) assumes 8-bit RGBA, so ask for it before querying the stride.
    if (w > 0 && h > 0 && AImageDecoder_setAndroidBitmapFormat(d, ANDROID_BITMAP_FORMAT_RGBA_8888) == ANDROID_IMAGE_DECODER_SUCCESS) {
      if (mode == COLOR_SRGB) AImageDecoder_setDataSpace(d, ADATASPACE_DISPLAY_P3);   // if unsupported, the file's own space is used
      float s = thumb ? std::min((float) kThumb / std::min(w, h), (float) kThumbMax / std::max(w, h))
                      : std::min((float) maxW / w, (float) maxH / h);
      int tw = w, th = h;
      if (s < 1.f) {
        tw = std::max(1, (int) lroundf(w * s));
        th = std::max(1, (int) lroundf(h * s));
        if (AImageDecoder_setTargetSize(d, tw, th) != ANDROID_IMAGE_DECODER_SUCCESS) { tw = w; th = h; }
      }
      size_t stride = AImageDecoder_getMinimumStride(d);
      r.px.n = stride * th;
      r.px.p.reset((size_t) tw * th <= kMaxPixels ? new (std::nothrow) uint8_t[r.px.n] : nullptr);   // not zeroed: the decoder writes every byte
      if (r.px.p && AImageDecoder_decodeImage(d, r.px.p.get(), stride, r.px.n) == ANDROID_IMAGE_DECODER_SUCCESS) {
        if (AImageDecoderHeaderInfo_getAlphaFlags(hi) != ANDROID_BITMAP_FLAGS_ALPHA_OPAQUE) checkerboard(r.px.p.get(), tw, th, stride);
        r.w = tw;
        r.h = th;
        ok = true;
      }
    }
    AImageDecoder_delete(d);
  }
  close(fd);
  if (!ok) { r.w = r.h = 0; r.px.p.reset(); r.px.n = 0; }
  return ok;
}

struct WCtx { int fd; bool ok; };
static bool wcb(void* c, const void* d, size_t n) {
  WCtx* w = (WCtx*) c;
  const char* p = (const char*) d;
  while (n) {
    ssize_t k = write(w->fd, p, n);
    if (k <= 0) { w->ok = false; return false; }
    p += k;
    n -= (size_t) k;
  }
  return true;
}

// Disk thumbnail cache: small JPEGs in the app's private dir, named by path-hash + mtime.
static void writeCache(const std::string& path, const Res& r) {
  if (r.w <= 0 || r.px.n < (size_t) r.w * r.h * 4) return;
  std::string tmp = path + "." + std::to_string(gettid());
  int fd = open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
  if (fd < 0) return;
  AndroidBitmapInfo bi;
  memset(&bi, 0, sizeof bi);
  bi.width = (uint32_t) r.w;
  bi.height = (uint32_t) r.h;
  bi.stride = (uint32_t) r.w * 4;
  bi.format = ANDROID_BITMAP_FORMAT_RGBA_8888;
  WCtx w{fd, true};
  int rc = AndroidBitmap_compress(&bi, ADATASPACE_SRGB, r.px.p.get(), ANDROID_BITMAP_COMPRESS_FORMAT_JPEG, 85, &w, wcb);
  close(fd);
  if (rc == ANDROID_BITMAP_RESULT_SUCCESS && w.ok) rename(tmp.c_str(), path.c_str());
  else unlink(tmp.c_str());
}

// Deletes caches of earlier builds. A joined thread, not a detached one: it stops early on quit.
static void purgeOld(std::vector<std::string> dirs) {
  setpriority(PRIO_PROCESS, gettid(), 19);
  for (const std::string& dir : dirs) {
    DIR* d = opendir(dir.c_str());
    if (!d) continue;
    while (dirent* e = readdir(d)) {
      if (quitting) break;
      if (e->d_name[0] == '.') continue;
      unlink((dir + "/" + e->d_name).c_str());
    }
    closedir(d);
    rmdir(dir.c_str());
  }
}

static std::string cachePath(const Job& j) {
  char b[64];
  snprintf(b, sizeof b, "/%llx_%llx.j", (unsigned long long) j.id, (unsigned long long) j.mt);
  return cacheDirs[j.mode] + b;
}

// Called from the main thread every frame. Turning it off must wake the warmers, and since their predicate reads the flag
// under `mu`, touch `mu` first so none of them is between its check and its wait.
static void setInteracting(bool on) {
  if (interacting.exchange(on) == on || on) return;
  { std::lock_guard<std::mutex> lk(mu); }
  cv.notify_all();
}

static void worker(int id) {
  setpriority(PRIO_PROCESS, gettid(), 10);   // never compete with the UI thread
  const bool warmer = id < 2;                // two workers fill the cache while nothing else is wanted
  for (;;) {
    Job j;
    std::string jpath;   // copied under mu: the Job's pointer must not be followed after unlocking
    FullReq fr;
    int kind;   // 1 screen-sized decode, 2 thumbnail wanted on screen, 3 cache warm-up
    {
      std::unique_lock<std::mutex> lk(mu);
      cv.wait(lk, [&] {
        return quitting || !fullQ.empty() || (!wanted.empty() && done.size() < kDoneCap) || (warmer && !interacting && warmPos < warmList.size());
      });
      if (quitting) return;
      if (!fullQ.empty()) {
        fr = std::move(fullQ.front());
        fullQ.pop_front();
        kind = 1;
      } else if (!wanted.empty() && done.size() < kDoneCap) {
        j = std::move(wanted.front());
        wanted.pop_front();
        jpath = *j.path;
        kind = 2;
      } else {
        j = warmList[warmPos++];
        jpath = *j.path;
        kind = 3;
      }
    }
    if (kind == 3) {
      std::string cp = cachePath(j);
      struct stat st;
      if (stat(cp.c_str(), &st) != 0) {
        Res w;
        if (decodeFile(jpath.c_str(), j.mode, true, 0, 0, w)) writeCache(cp, w);
      }
      continue;
    }
    Res r;
    r.epoch = kind == 1 ? fr.epoch : j.epoch;
    r.idx = kind == 1 ? fr.idx : j.idx;
    bool cacheMiss = false;
    std::string cp;
    setpriority(PRIO_PROCESS, gettid(), kind == 1 ? 0 : 10);   // the photo being viewed gets normal priority, background thumbs stay low
    double d0 = nowMs();
    if (kind == 1) {
      r.pos = fr.pos; r.full = true; r.hi = fr.hi;
      decodeFile(fr.path.c_str(), fr.mode, false, fr.w, fr.h, r);
      if (fr.hi) { hiWaitMs = (int) (d0 - (double) hiAsk.load()); hiDecMs = (int) (nowMs() - d0); }
      int64_t us = (int64_t) ((nowMs() - d0) * 1000);
      fdN++; fdUs += us;
      int64_t m = fdMaxUs.load();
      while (us > m && !fdMaxUs.compare_exchange_weak(m, us)) {}
    } else {
      cp = cachePath(j);
      if (!decodeFile(cp.c_str(), COLOR_DEVICE_DEFAULT, false, 16384, 16384, r)) {   // cache hit: tiny file, no scaling, and no conversion (it was converted before it was cached)
        if (decodeFile(jpath.c_str(), j.mode, true, 0, 0, r)) cacheMiss = true;
      }
      int64_t us = (int64_t) ((nowMs() - d0) * 1000);
      decN++; decUs += us;
      int64_t m = decMaxUs.load();
      while (us > m && !decMaxUs.compare_exchange_weak(m, us)) {}
    }
    if (cacheMiss) {   // hand the thumbnail over first, compress it to disk afterwards: the JPEG encode is not on the latency path
      Res c;
      c.idx = r.idx; c.epoch = r.epoch; c.w = r.w; c.h = r.h;
      c.px.n = r.px.n;
      c.px.p.reset(new (std::nothrow) uint8_t[c.px.n]);
      if (!c.px.p) {   // no memory for a second copy: show it, skip caching this time
        {
          std::lock_guard<std::mutex> lk(mu);
          done.push_back(std::move(r));
        }
        cvUp.notify_one();
        ALooper_wake(mainLooper);
        continue;
      }
      memcpy(c.px.p.get(), r.px.p.get(), c.px.n);
      {
        std::lock_guard<std::mutex> lk(mu);
        done.push_back(std::move(c));
      }
      cvUp.notify_one();
      ALooper_wake(mainLooper);
      writeCache(cp, r);
      continue;
    }
    {
      std::lock_guard<std::mutex> lk(mu);
      if (kind == 1) done.push_front(std::move(r)); else done.push_back(std::move(r));
    }
    cvUp.notify_one();
    ALooper_wake(mainLooper);
  }
}

// ------------------------------------------------------------------ layout / scrolling (direct, hard-clamped)
// Every layout value is a whole number of pixels so all rows move in lockstep (no 1 px gap flicker).
static void metrics() {
  if (curW <= 0) return;
  cols = curW > curH ? 5 : 3;
  gap = std::max(1.f, roundf(dp));
  cellSz = floorf((curW - gap * (cols - 1)) / cols);
  pitch = cellSz + gap;
  gx0 = floorf((curW - (cols * cellSz + gap * (cols - 1))) * .5f);
  rowH = roundf(64 * dp);
}

static float maxScroll() {
  float ch = 0;
  if (view == LIST) {
    ch = folders.size() * rowH;
  } else if (view == GRID && curFolder < (int) folders.size()) {
    int n = (int) folders[curFolder].items.size();
    ch = ((n + cols - 1) / cols) * pitch - gap;
  }
  return std::max(0.f, ch - curH);
}

static void scrollBy(float d) {
  float& s = (view == LIST) ? listScroll : gridScroll;
  s = std::min(std::max(s + d, 0.f), maxScroll());
  if (d != 0) scrollDir = d > 0 ? 1 : -1;
}

struct Track { float x[32], y[32]; int64_t t[32]; int head, n; bool down; };
static Track tr[16];
static void add(Track& k, float x, float y, int64_t t) {
  k.head = (k.head + 1) & 31; k.x[k.head] = x; k.y[k.head] = y; k.t[k.head] = t; if (k.n < 32) k.n++;
}
// Finger position at time t: interpolate, or extrapolate at most 8 ms past the newest sample.
static void at(const Track& k, int64_t t, float& x, float& y) {
  int b = k.head; x = k.x[b]; y = k.y[b];
  if (k.n < 2) return;
  int a = (b + 31) & 31;
  for (int i = 2; i < k.n && k.t[a] > t; i++) { b = a; a = (a + 31) & 31; }
  if (k.t[b] <= k.t[a]) return;
  float f = (float)(std::min<int64_t>(t, k.t[b] + 8000000) - k.t[a]) / (float)(k.t[b] - k.t[a]);
  f = std::max(f, 0.f);
  x = k.x[a] + (k.x[b] - k.x[a]) * f; y = k.y[a] + (k.y[b] - k.y[a]) * f;
}
// Android feel, reimplemented from AOSP's OverScroller spline and LSQ2 VelocityTracker
// (Copyright The Android Open Source Project, Apache License 2.0: http://www.apache.org/licenses/LICENSE-2.0).
static float spline[101];
static void initSpline() {
  const float P1 = .175f, P2 = .35f;
  for (int i = 0; i < 100; i++) {
    float lo = 0, hi = 1, x = 0, c = 0;
    for (int k = 0; k < 30; k++) {
      x = (lo + hi) / 2; c = 3 * x * (1 - x);
      if (c * ((1 - x) * P1 + x * P2) + x * x * x > i / 100.f) hi = x; else lo = x;
    }
    spline[i] = c * ((1 - x) * .5f + x) + x * x * x;
  }
  spline[100] = 1;
}
static Fling makeFling(float v) {
  if (std::fabs(v) < 50 * dp) return {0, 0, 0};
  const float rate = std::log(.78f) / std::log(.9f), k = .015f * 9.80665f * 39.37f * dp * 160 * .84f;
  float l = std::log(.35f * std::fabs(v) / k);
  return {std::copysign(k * std::exp(rate / (rate - 1) * l), v), (int)(1000 * std::exp(l / (rate - 1))) / 1000.f, 0};
}
static float step(Fling& f, float t) {
  if (f.dur <= 0) return 0;
  float u = std::min(std::max(t / f.dur, 0.f), 1.f) * 100; int i = std::min((int)u, 99);
  float pos = f.dist * (spline[i] + (u - i) * (spline[i + 1] - spline[i])), d = pos - f.prev;
  f.prev = pos; if (u >= 100) f.dur = 0;
  return d;
}
// Fit p = a + b*t + c*t^2 to the last 100 ms (20 samples at most); b is the velocity at release.
static float lsq2(const Track& k, const float* p) {
  double s0 = 0, s1 = 0, s2 = 0, s3 = 0, s4 = 0, r0 = 0, r1 = 0, r2 = 0;
  int64_t newest = k.t[k.head], later = newest;
  for (int i = 0; i < k.n && i < 20; i++) {
    int j = (k.head + 32 - i) & 31;
    if (newest - k.t[j] > 100000000 || later - k.t[j] > 40000000) break;
    if (i && k.t[j] == later) continue;
    later = k.t[j];
    double t = (k.t[j] - newest) / 1e9, v = p[j] - p[k.head];
    s0++; s1 += t; s2 += t * t; s3 += t * t * t; s4 += t * t * t * t; r0 += v; r1 += v * t; r2 += v * t * t;
  }
  double det = s0 * (s2 * s4 - s3 * s3) - s1 * (s1 * s4 - s3 * s2) + s2 * (s1 * s3 - s2 * s2);
  if (s0 >= 3 && std::fabs(det) > 1e-12)
    return (float)((s0 * (r1 * s4 - s3 * r2) - r0 * (s1 * s4 - s3 * s2) + s2 * (s1 * r2 - r1 * s2)) / det);
  double d = s0 * s2 - s1 * s1;
  return d > 1e-12 ? (float)((s0 * r1 - s1 * r0) / d) : 0.f;
}
static int actId, pidA, pidB; static bool fresh, frozen;
static Fling panX_f, panY_f; static int64_t panT, pinchEnd;
static float releaseVel(const Track& k, const float* p, int64_t up) {
  Track q = k; q.head = (k.head + 31) & 31; q.n--;   // the lift-off event is not a movement
  if (q.n < 2 || up - q.t[q.head] > 40000000) return 0;
  float lim = kFlingMaxVel * dp;
  return (float)(int)std::min(std::max(lsq2(q, p == k.x ? q.x : q.y), -lim), lim);
}
static int viewIdx() { return folders[curFolder].items[viewPos]; }

static FTex* fullFor(int idx) {
  for (auto& f : fulls) if (f.t && f.idx == idx) return &f;
  return nullptr;
}

// Size of the current photo when it fits the screen (zoom 1). False while no texture exists yet.
static bool fitSize(float& fw, float& fh) {
  if (view != VIEW || curFolder >= (int) folders.size() || curW <= 0 || curH <= 0) return false;
  const auto& items = folders[curFolder].items;
  if (viewPos < 0 || viewPos >= (int) items.size()) return false;
  int idx = items[viewPos], w = 0, h = 0;
  if (FTex* f = fullFor(idx)) { w = f->w; h = f->h; }
  else if (slots[idx].st == S_READY) { w = slots[idx].w; h = slots[idx].h; }
  if (w <= 0 || h <= 0) return false;
  float s = std::min((float) curW / w, (float) curH / h);
  fw = w * s;
  fh = h * s;
  return true;
}

// Hard clamp: zoom 1..kMaxZoom, and the photo always covers the screen (centred on an axis where it is smaller).
static void clampPan() {
  float fw, fh;
  if (!fitSize(fw, fh)) { zoom = 1; panX = panY = 0; return; }
  zoom = std::min(std::max(zoom, 1.f), kMaxZoom);
  float mx = std::max(0.f, (fw * zoom - curW) * .5f), my = std::max(0.f, (fh * zoom - curH) * .5f);
  panX = std::min(std::max(panX, -mx), mx);
  panY = std::min(std::max(panY, -my), my);
}

static void resetZoom() {
  zoom = 1; panX = panY = 0;
  panX_f.dur = panY_f.dur = 0;
  lastTapT = 0;
  if (hiT.t) trashTex(hiT.t);
  hiT = FTex();
  hiReqIdx = -1;
}

// Zoomed in: the screen-sized decode is too soft, so ask once for a big one (long side up to hiCap).
// 1 = progressive JPEG, 0 = baseline, -1 = not a JPEG / unknown (walks the segment headers only)
static int progressive(const char* path) {
  FILE* f = fopen(path, "rb");
  if (!f) return -1;
  int res = -1;
  if (fgetc(f) == 0xFF && fgetc(f) == 0xD8) {
    while (fgetc(f) == 0xFF) {
      int m = fgetc(f);
      while (m == 0xFF) m = fgetc(f);
      if (m == 0xC2) { res = 1; break; }
      if (m == 0xC0 || m == 0xC1) { res = 0; break; }
      int a = fgetc(f), b = fgetc(f);
      if (b == EOF || fseek(f, ((a << 8) | b) - 2, SEEK_CUR) != 0) break;
    }
  }
  fclose(f);
  return res;
}

static void requestHi() {
  const auto& items = folders[curFolder].items;
  if (viewPos < 0 || viewPos >= (int) items.size()) return;
  int idx = items[viewPos];
  if (hiReqIdx == idx) return;
  hiReqIdx = idx;
  {
    std::lock_guard<std::mutex> lk(mu);
    FullReq q{idx, viewPos, epoch, true, hiCap, hiCap, imgs[idx].path, (uint8_t) colorMode};
    hiAsk = (int64_t) nowMs();
    fullQ.push_front(q);   // the photo on screen goes first; the other workers take the neighbours
  }
  cv.notify_all();
}

// Zoom to z1 right now, keeping the photo point under screen point (fx, fy) where it is.
static void zoomTo(float fx, float fy, float z1) {
  float fw, fh;
  if (!fitSize(fw, fh)) return;
  float k = z1 / zoom, cx = curW * .5f, cy = curH * .5f;
  panX = (fx - cx) - (fx - cx - panX) * k;
  panY = (fy - cy) - (fy - cy - panY) * k;
  zoom = z1;
  clampPan();
}

// Ask for the current photo and its neighbours at screen size (current first, then the swipe direction).
static void requestFull() {
  resetZoom();
  const auto& items = folders[curFolder].items;
  const int n = (int) items.size();
  static const int order[5] = {0, 1, -1, 2, -2};
  bool curReady = fullFor(viewIdx()) != nullptr;
  {
    std::lock_guard<std::mutex> lk(mu);
    for (const FullReq& q : fullQ) slots[q.idx].fl = 0;   // dropped requests become requestable again
    fullQ.clear();
    for (int k = 0; k < 5; k++) {
      int pos = viewPos + order[k] * viewDir;
      if (pos < 0 || pos >= n) continue;
      int idx = items[pos];
      if (fullFor(idx) || slots[idx].fl) continue;
      slots[idx].fl = 1;
      fullQ.push_back(FullReq{idx, pos, epoch, false, curW, curH, imgs[idx].path, (uint8_t) colorMode});
    }
  }
  if (curReady) lg("viewer: current already decoded (instant)");
  cv.notify_all();
  dirty = true;
}

static void clearFulls() {
  resetZoom();
  for (auto& f : fulls) { if (f.t) trashTex(f.t); f = FTex(); }
  std::lock_guard<std::mutex> lk(mu);
  for (const FullReq& q : fullQ) slots[q.idx].fl = 0;
  fullQ.clear();
}

static bool goBack() {
  flingVel = 0;   // a coast never carries over to another screen
  if (view == VIEW) { view = GRID; clearFulls(); dirty = true; return true; }
  if (view == GRID) { view = LIST; if (nowMs() - scanStartMs > kRescanMs) needScan = true; dirty = true; return true; }
  return false;
}

// ------------------------------------------------------------------ diagnostics
static std::string buildMeta() {
  char model[PROP_VALUE_MAX] = "?";
  __system_property_get("ro.product.model", model);
  char b[240];
  snprintf(b, sizeof b, "brute-gallery log | %s | sdk %d | %dx%d dp%.2f | panel %.0fHz (asked %.0f) | cols %d | upState %d | workers %d | thumb %d",
           model, app->activity->sdkVersion, curW, curH, dp, panelHz, kTargetHz, cols, (int) upState, kWorkers, kThumb);
  return b;
}

// Replaces the clipboard: plain file write. Read it with  adb shell run-as dev.brute.gallery cat files/log.txt
static void writeLog() {
  bool ok = false;
  if (FILE* f = fopen(logPath.c_str(), "w")) {
    std::string m = buildMeta();
    fputs(m.c_str(), f);
    fputc('\n', f);
    for (auto& l : logQ) { fputs(l.c_str(), f); fputc('\n', f); }
    ok = fclose(f) == 0;
  }
  lg(ok ? "log saved: %s" : "log save FAILED: %s", logPath.c_str());
  copiedUntil = nowMs() + 2500;
  statsLast = 0;
  dirty = true;
}

// ------------------------------------------------------------------ settings
static void loadSettings() {
  if (FILE* f = fopen(settingsPath.c_str(), "r")) {
    if (fgetc(f) == '0') colorMode = COLOR_SRGB;
    fclose(f);
  }
}

static void saveSettings() {
  const std::string tmp = settingsPath + ".tmp";
  FILE* f = fopen(tmp.c_str(), "w");
  if (!f) return;
  bool ok = fputc(colorMode == COLOR_DEVICE_DEFAULT ? '1' : '0', f) != EOF;
  ok = (fclose(f) == 0) && ok;
  if (ok) rename(tmp.c_str(), settingsPath.c_str()); else unlink(tmp.c_str());
}

static void setColorMode(ColorMode m) {
  if (m == colorMode) return;
  colorMode = m;
  saveSettings();
  for (int i : resident) trashTex(slots[i].t);
  resident.clear();
  slots.assign(imgs.size(), Slot());
  epoch++;   // anything still decoding in the old mode is dropped on arrival
  {
    std::lock_guard<std::mutex> lk(mu);
    wanted.clear();
    fullQ.clear();
    done.clear();
    warmList.clear();
    for (size_t i = 0; i < imgs.size(); i++) warmList.push_back(Job{(int) i, epoch, imgs[i].id, imgs[i].mt, &imgs[i].path, (uint8_t) colorMode});
    warmPos = 0;
  }
  cv.notify_all();
  dirty = true;
}

// The sRGB switch in the full view: bottom right, clear of the side and bottom gesture zones.
static void switchRect(float& x, float& y, float& w, float& h) {
  w = 4.f * 8 * fscale(16) + 90 * dp;
  h = 48 * dp;
  x = curW - w - 28 * dp;
  y = curH - h - 48 * dp;
}

// ------------------------------------------------------------------ input: resampled once per frame, Android-style fling
static void tap(float x, float y) {
  if (kStats && ovlW > 0 && x < ovlW && y < ovlH) { writeLog(); return; }
  if (view == LIST) {
    int r = (int) floorf((y + listScroll) / rowH);
    if (r >= 0 && r < (int) folders.size()) { curFolder = r; view = GRID; gridScroll = 0; }
  } else if (view == GRID && curFolder < (int) folders.size()) {
    int c = (int) floorf((x - gx0) / pitch), r = (int) floorf((y + gridScroll) / pitch);
    int i = r * cols + c;
    if (c >= 0 && c < cols && r >= 0 && i < (int) folders[curFolder].items.size()) {
      viewPos = i;
      view = VIEW;
      viewDir = 1;
      requestFull();
    }
  } else if (view == VIEW) {
    float bx, by, bw, bh;
    switchRect(bx, by, bw, bh);
    if (x >= bx && x < bx + bw && y >= by && y < by + bh) {
      setColorMode(colorMode == COLOR_SRGB ? COLOR_DEVICE_DEFAULT : COLOR_SRGB);
      clearFulls();    // the screen-sized textures were decoded in the old mode: drop them and decode again
      requestFull();
      return;
    }
    // double tap: instant 1x <-> kDoubleTapZoom around the tap
    double now = nowMs();
    if (lastTapT > 0 && now - lastTapT < 300 && std::hypot(x - lastTapX, y - lastTapY) < 48 * dp) {
      lastTapT = 0;
      zoomTo(x, y, zoom > 1.001f ? 1.f : kDoubleTapZoom);
    } else {
      lastTapT = now; lastTapX = x; lastTapY = y;
    }
  }
}

static void swipe(float x, float y) {
  float dx = x - tx0, dy = y - ty0;
  if (fabsf(dx) > curW * 0.12f && fabsf(dx) > fabsf(dy)) {
    int n = (int) folders[curFolder].items.size();
    int np = viewPos + (dx < 0 ? 1 : -1);
    if (np >= 0 && np < n) { viewPos = np; viewDir = dx < 0 ? 1 : -1; requestFull(); }
  }
}

// Two fingers in the viewer: the first two pointers still down (skip = pointer that just lifted, or -1).
static bool startPinch(AInputEvent* e, int skip) {
  int n = (int) AMotionEvent_getPointerCount(e), a = -1, b = -1;
  for (int i = 0; i < n && b < 0; i++) {
    if (i == skip) continue;
    if (a < 0) a = i; else b = i;
  }
  if (b < 0) { pinching = false; return false; }
  float x0 = AMotionEvent_getX(e, a), y0 = AMotionEvent_getY(e, a), x1 = AMotionEvent_getX(e, b), y1 = AMotionEvent_getY(e, b);
  pinchX = (x0 + x1) * .5f;
  pinchY = (y0 + y1) * .5f;
  pinchDist = std::hypot(x1 - x0, y1 - y0);
  pidA = AMotionEvent_getPointerId(e, a) & 15; pidB = AMotionEvent_getPointerId(e, b) & 15;
  pinching = true;
  fresh = true;
  gestureZoom = true;
  moved = true;
  return true;
}

// Zoom by the change in finger distance, hard-clamped, keeping the point under the midpoint under the midpoint.
static void pinchMove(float x0, float y0, float x1, float y1) {
  float mx = (x0 + x1) * .5f, my = (y0 + y1) * .5f, dist = std::hypot(x1 - x0, y1 - y0);
  float z0 = zoom;
  if (pinchDist > 1.f && dist > 1.f) zoom = std::min(std::max(zoom * dist / pinchDist, 1.f), kMaxZoom);
  float k = zoom / z0, cx = curW * .5f, cy = curH * .5f;
  panX = (mx - cx) - (pinchX - cx - panX) * k;
  panY = (my - cy) - (pinchY - cy - panY) * k;
  pinchX = mx; pinchY = my; pinchDist = dist;
  clampPan();
}

// One finger: scroll the list/grid or pan a zoomed photo by exactly the finger's travel, applied the moment it arrives.
static void touchStep(float x, float y) {
  if (!moved && std::hypot(x - tx0, y - ty0) > (view == VIEW && zoom > 1.001f ? 3 : 8) * dp) {
    moved = true;
    tlx = x; tly = y;   // start from here, like Android's own scrolling: no slop-sized jump on the first move
  }
  if (moved && !ignoreTouch) {
    if (view != VIEW) {
      if (y != tly) scrollBy(tly - y);
    } else if (zoom > 1.001f) {
      panX += x - tlx;
      panY += y - tly;
      clampPan();
    }
  }
  tlx = x;
  tly = y;
}

// event delivery counters, reset per pinch. [0] = handled by the looper, [1] = by the read inside frame()
static int evN[2], smpN, leftN; static double lateSum[2], lateMax[2]; static bool inFrameRead;
// Pinch recorder: one line per gesture in /storage/emulated/0/rapide-zoom.txt
static void pinchLog(int64_t vs) {
  static bool on, sharp;
  static int frames, late;
  static int64_t prev, period = 1000000000, begin, fingerT, up0;
  static double ageSum, ageMax, errSum, errMax, gapMax, delay;
  static float z0, d0;
  int64_t gap = prev ? vs - prev : 0;
  prev = vs;
  if (gap > 6000000 && gap < period) period = gap;
  if (touching && pinching) {
    const Track &a = tr[pidA], &b = tr[pidB];
    float d = std::hypot(b.x[b.head] - a.x[a.head], b.y[b.head] - a.y[a.head]);
    int64_t ev = std::max(a.t[a.head], b.t[b.head]);
    if (!on) {
      on = true; sharp = hiT.t != 0; frames = late = 0; begin = vs; fingerT = 0; up0 = upN;
      evN[0] = evN[1] = smpN = leftN = 0; lateSum[0] = lateSum[1] = lateMax[0] = lateMax[1] = 0;
      ageSum = ageMax = errSum = errMax = gapMax = 0; delay = -1; z0 = zoom; d0 = d;
      return;
    }
    frames++;
    if (gap > period * 3 / 2) late++;
    gapMax = std::max(gapMax, gap / 1e6);
    double age = nowMs() - ev / 1e6;
    ageSum += age; ageMax = std::max(ageMax, age);
    if (d0 > 1) {
      float want = std::min(std::max(z0 * d / d0, 1.f), kMaxZoom);
      double err = std::fabs(zoom / want - 1) * 100;
      errSum += err; errMax = std::max(errMax, err);
    }
    if (!fingerT && std::fabs(d - d0) > 2) fingerT = ev;
    if (fingerT && delay < 0 && std::fabs(zoom - z0) > .001f) delay = nowMs() - fingerT / 1e6;
  } else if (on) {
    on = false;
    if (!frames) return;
    FILE* f = fopen("/storage/emulated/0/rapide-zoom.txt", "a");
    if (!f) return;
    fprintf(f, "ms %.0f zoom %.2f>%.2f | frames %d late %d worst %.1f period %.1f | age %.1f/%.1f | err%% %.1f/%.1f | start %.1f | uploads %lld sharpAtStart %d\n",
            (vs - begin) / 1e6, z0, zoom, frames, late, gapMax, period / 1e6, ageSum / frames, ageMax,
            errSum / frames, errMax, delay, (long long) (upN - up0), (int) sharp);
    fprintf(f, "  events looper %d late %.1f/%.1f | frame %d late %.1f/%.1f | samples %d | leftInQueue %d\n",
            evN[0], lateSum[0] / std::max(evN[0], 1), lateMax[0], evN[1], lateSum[1] / std::max(evN[1], 1), lateMax[1], smpN, leftN);
    fclose(f);
  }
}

// Once per vsync: move by where the fingers were 5 ms ago.
static void motionStep(int64_t now) {
  if (!touching || frozen) return;
  float x, y, x2, y2;
  if (pinching) {
    at(tr[pidA], now - 5000000, x, y); at(tr[pidB], now - 5000000, x2, y2);
    if (fresh) { pinchX = (x + x2) * .5f; pinchY = (y + y2) * .5f; pinchDist = std::hypot(x2 - x, y2 - y); fresh = false; }
    else pinchMove(x, y, x2, y2);
  } else if (moved) {
    at(tr[actId], now - 5000000, x, y);
    if (fresh) { tlx = x; tly = y; fresh = false; }
    touchStep(x, y);
  }
}

static int32_t onInput(android_app*, AInputEvent* e) {
  int type = AInputEvent_getType(e);
  if (type == AINPUT_EVENT_TYPE_MOTION) {
    int action = AMotionEvent_getAction(e) & AMOTION_EVENT_ACTION_MASK;
    float x = AMotionEvent_getX(e, 0), y = AMotionEvent_getY(e, 0);
    int64_t et = AMotionEvent_getEventTime(e);
    if (action == AMOTION_EVENT_ACTION_MOVE && pinching) {
      int w = inFrameRead; double late = nowMs() - et / 1e6;
      evN[w]++; lateSum[w] += late; lateMax[w] = std::max(lateMax[w], late);
      smpN += 1 + (int) AMotionEvent_getHistorySize(e);
    }
    int idx = AMotionEvent_getAction(e) >> AMOTION_EVENT_ACTION_POINTER_INDEX_SHIFT;
    for (size_t i = 0; i < AMotionEvent_getPointerCount(e); i++) {
      Track& k = tr[AMotionEvent_getPointerId(e, i) & 15];
      if (action == AMOTION_EVENT_ACTION_DOWN || (action == AMOTION_EVENT_ACTION_POINTER_DOWN && (int) i == idx)) k.n = 0;
      for (size_t h = 0; h < AMotionEvent_getHistorySize(e); h++)
        add(k, AMotionEvent_getHistoricalX(e, i, h), AMotionEvent_getHistoricalY(e, i, h), AMotionEvent_getHistoricalEventTime(e, h));
      add(k, AMotionEvent_getX(e, i), AMotionEvent_getY(e, i), et);
    }
    if (action == AMOTION_EVENT_ACTION_DOWN) {
      tx0 = tlx = x; ty0 = tly = y;
      caughtFling = flingVel != 0 || panX_f.dur > 0 || panY_f.dur > 0;
      flingVel = 0; listF.dur = panX_f.dur = panY_f.dur = 0;   // a touch kills any coast for good
      actId = AMotionEvent_getPointerId(e, 0) & 15; frozen = false; fresh = true;
      moved = false; touching = true; pinching = false; gestureZoom = false;
      panStartX = panX;
      float ed = 24 * dp;   // system gesture zones (back / home)
      sideTouch = x < ed || x > curW - ed;   // side edge: no taps or photo swipes, vertical scrolling still works
      ignoreTouch = y > curH - 32 * dp;      // bottom edge (home gesture): ignore completely
      lastVs = 0;
    } else if (action == AMOTION_EVENT_ACTION_MOVE) {
      evMs = AMotionEvent_getEventTime(e) / 1e6;
      if (!pinching && !frozen && !moved &&
          std::hypot(x - tx0, y - ty0) > (view == VIEW && zoom > 1.001f ? 3 : 8) * dp) { moved = true; fresh = true; }
    } else if (action == AMOTION_EVENT_ACTION_POINTER_DOWN) {
      if (view != VIEW) frozen = true;   // second finger: no scroll or fling until all fingers lift
      else if (!ignoreTouch) startPinch(e, -1);
    } else if (action == AMOTION_EVENT_ACTION_POINTER_UP) {
      int up = (int) ((AMotionEvent_getAction(e) & AMOTION_EVENT_ACTION_POINTER_INDEX_MASK) >> AMOTION_EVENT_ACTION_POINTER_INDEX_SHIFT);
      if (pinching && !startPinch(e, up)) {   // one finger left: it carries on as a pan from where it is, no jump
        actId = AMotionEvent_getPointerId(e, up == 0 ? 1 : 0) & 15;
        moved = true; fresh = true;
        panStartX = panX;
        pinchEnd = et; tr[actId].n = 1;   // forget the pinch motion
      }
    } else if (action == AMOTION_EVENT_ACTION_CANCEL) {
      touching = false;   // the system took the gesture (back/home swipe)
      pinching = false;
      flingVel = 0;
    } else if (action == AMOTION_EVENT_ACTION_UP) {
      bool pinching_at_up = pinching;
      touching = false;
      pinching = false;
      flingVel = 0;
      if (moved && !ignoreTouch && !frozen) {
        const Track& k = tr[actId];
        float vx = releaseVel(k, k.x, et), vy = releaseVel(k, k.y, et);
        if (view != VIEW) {
          if (fabsf(vy) > kFlingMinVel * dp) { listF = makeFling(vy); listT = et; flingVel = -vy; }
        } else if (zoom > 1.001f && !pinching_at_up && (!gestureZoom || et - pinchEnd > 100000000)) { panX_f = makeFling(vx); panY_f = makeFling(vy); panT = et; }
      }
      if (ignoreTouch) {}
      else if (!moved) { if (!sideTouch && !caughtFling) tap(x, y); }
      else if (view == VIEW) {
        if (zoom > 1.001f) {   // zoomed: no photo change unless the pan started at that edge and the finger went far
          float fw, fh, dx = x - tx0;
          if (!gestureZoom && !sideTouch && fitSize(fw, fh) && fabsf(dx) > curW * 0.25f && fabsf(dx) > 2 * fabsf(y - ty0)) {
            float mx = std::max(0.f, (fw * zoom - curW) * .5f);
            if (dx > 0 ? panStartX >= mx - 2 : panStartX <= 2 - mx) swipe(x, y);
          }
        } else if (!sideTouch && !gestureZoom) {
          swipe(x, y);
        }
      }
    }
    dirty = true;
    return 1;
  }
  if (type == AINPUT_EVENT_TYPE_KEY && AKeyEvent_getKeyCode(e) == AKEYCODE_BACK && view != LIST) {
    if (AKeyEvent_getAction(e) == AKEY_EVENT_ACTION_UP) goBack();
    return 1;
  }
  return 0;
}

static void onCmd(android_app* a, int32_t cmd) {
  if (cmd == APP_CMD_INIT_WINDOW && a->window) initWindow(a->window);
  else if (cmd == APP_CMD_TERM_WINDOW) { flingVel = 0; setInteracting(false); termWindow(); }
  else if (cmd == APP_CMD_RESUME) needScan = true;   // also what follows the permission dialog
  dirty = true;
}

// ------------------------------------------------------------------ per-frame work
static void wantImg(int i) { wantIdx.push_back(i); }

// Replace the decode queue with this frame's wish list. Jobs nobody picked up yet go back to "not requested";
// everything wanted and not already requested/ready/failed is queued in priority order. Dense slot state, no hashing.
static void publishWanted() {
  std::lock_guard<std::mutex> lk(mu);
  const bool wasEmpty = wanted.empty();   // workers only sleep on an empty queue (or a full `done`, which the uploader wakes them for)
  for (const Job& j : wanted) slots[j.idx].st = S_NONE;
  wanted.clear();
  for (int i : wantIdx) {
    Slot& s = slots[i];
    if (s.st == S_READY) s.use = frameNo;   // wanted counts as used, or eviction and re-decode chase each other forever
    if (s.st != S_NONE) continue;
    s.st = S_REQ;
    wanted.push_back(Job{i, epoch, imgs[i].id, imgs[i].mt, &imgs[i].path, (uint8_t) colorMode});
  }
  if (wasEmpty && !wanted.empty()) cv.notify_all();
  wantIdx.clear();
}

// Adopt textures finished by the upload thread (no GL work on the main thread).
static bool drain() {
  static std::vector<Rdy> rd;
  rd.clear();
  bool more = false;
  {
    std::lock_guard<std::mutex> lk(mu);
    for (RdyBatch& b : ready) pending.push_back(std::move(b));
    ready.clear();
  }
  size_t nb = 0;
  for (; nb < pending.size(); nb++) {   // in order; a batch is adopted only once the GPU has finished its uploads
    RdyBatch& b = pending[nb];
    if (b.sync) {
      if (glClientWaitSync(b.sync, 0, 0) == GL_TIMEOUT_EXPIRED) break;
      glDeleteSync(b.sync);
      b.sync = nullptr;
    }
    for (const Rdy& o : b.items) rd.push_back(o);
  }
  pending.erase(pending.begin(), pending.begin() + (std::ptrdiff_t) nb);
  if (!pending.empty()) dirty = true;   // poll the fence again next frame
  if (upState == 2) {   // fallback: shared context unavailable, upload inline
    static std::vector<Res> b;
    b.clear();
    {
      std::lock_guard<std::mutex> lk(mu);
      while (!done.empty() && b.size() < 4) { b.push_back(std::move(done.front())); done.pop_front(); }
      more = !done.empty();
    }
    if (!b.empty()) cv.notify_all();
    for (Res& r : b) processUp(r, rd);
  }
  bool changed = false;
  for (Rdy& o : rd) {
    if (o.epoch != epoch || o.idx < 0 || o.idx >= (int) slots.size()) { trashTex(o.t); continue; }   // from before the last rescan
    if (o.full) {
      const bool inView = o.t && view == VIEW && curFolder < (int) folders.size();
      if (o.hi) {   // hi-res decode for zooming: keep only if it is still the photo on screen
        if (inView && o.idx == viewIdx()) {
          if (hiT.t) trashTex(hiT.t);
          hiT = FTex{o.t, o.w, o.h, o.idx, o.pos};
          lg("viewer: hi-res %dx%d ready", o.w, o.h);
          changed = true;
        } else {
          trashTex(o.t);
        }
        continue;
      }
      slots[o.idx].fl = 0;
      slots[o.idx].bad = !o.t;
      if (!o.t) changed = true;   // redraw, so the viewer can say it failed
      bool ok = false;
      if (inView) {
        const auto& items = folders[curFolder].items;
        ok = o.pos >= 0 && o.pos < (int) items.size() && items[o.pos] == o.idx && abs(o.pos - viewPos) <= 2;
      }
      if (!ok) { trashTex(o.t); continue; }
      FTex* f = fullFor(o.idx);
      if (f) trashTex(f->t);
      else for (auto& s : fulls) if (!s.t) { f = &s; break; }
      *f = FTex{o.t, o.w, o.h, o.idx, o.pos};
      if (o.idx == viewIdx()) lg("viewer: sharp %dx%d", o.w, o.h);
      int cnt = 0;
      for (auto& s : fulls) if (s.t) cnt++;
      if (cnt > kFullKeep) {   // keep the closest to the current photo
        FTex* farthest = nullptr;
        for (auto& s : fulls) if (s.t && (!farthest || abs(s.pos - viewPos) > abs(farthest->pos - viewPos))) farthest = &s;
        trashTex(farthest->t);
        *farthest = FTex();
      }
      changed = true;
      continue;
    }
    Slot& s = slots[o.idx];
    if (!o.t) { s.st = S_FAIL; continue; }
    if (s.t) trashTex(s.t); else resident.push_back(o.idx);
    s.t = o.t; s.w = (uint16_t) o.w; s.h = (uint16_t) o.h; s.use = frameNo; s.st = S_READY;
    if (!firstThumb) firstThumb = nowMs() - tStart;
    changed = true;
  }
  if (changed && resident.size() > kMaxTex) {   // evict least-recently-drawn (never what was drawn last frame)
    static std::vector<std::pair<uint32_t, int>> v;
    v.clear();
    for (int i : resident) if (slots[i].use != frameNo) v.push_back({slots[i].use, i});
    std::sort(v.begin(), v.end());
    size_t del = std::min(v.size(), resident.size() - kMaxTex + 32);
    for (size_t k = 0; k < del; k++) {
      Slot& s = slots[v[k].second];
      trashTex(s.t);
      s.t = 0; s.w = s.h = 0; s.st = S_NONE;
    }
    resident.erase(std::remove_if(resident.begin(), resident.end(), [](int i) { return slots[i].t == 0; }), resident.end());
  }
  if (more) dirty = true;
  return changed;
}

static void applyScan() {
  if (view != LIST) return;   // keep indices stable while a folder is open
  ScanRes r;
  double queryMs;
  {
    std::lock_guard<std::mutex> lk(mu);
    if (!scanReady) return;
    r = std::move(scanRes);
    queryMs = scanMs;
    scanReady = false;
  }
  lg("scan: %zu images, %zu folders, walk %.0f ms, %.0f ms until applied%s", r.imgs.size(), r.folders.size(), queryMs,
     nowMs() - scanStartMs, r.denied ? " | EACCES on root: grant All files access" : "");

  bool same = r.imgs.size() == imgs.size();   // identical result: keep everything (no rebuild, no cache re-warm from zero)
  for (size_t i = 0; same && i < imgs.size(); i++)
    same = r.imgs[i].id == imgs[i].id && r.imgs[i].mt == imgs[i].mt && r.imgs[i].path == imgs[i].path;
  if (same) { lg("scan: unchanged"); return; }

  for (int i : resident) trashTex(slots[i].t);   // new index space: everything resident goes, the disk cache makes it cheap to come back
  resident.clear();
  slots.assign(r.imgs.size(), Slot());
  epoch++;
  folders = std::move(r.folders);
  {
    std::lock_guard<std::mutex> lk(mu);
    wanted.clear();
    fullQ.clear();
    done.clear();
    warmList.clear();
    imgs = std::move(r.imgs);   // under mu, in the same section that drops every Job pointing into the old storage
    warmList.reserve(imgs.size());
    for (size_t i = 0; i < imgs.size(); i++) warmList.push_back(Job{(int) i, epoch, imgs[i].id, imgs[i].mt, &imgs[i].path, (uint8_t) colorMode});
    warmPos = 0;
  }
  cv.notify_all();
  dirty = true;
}

static void drawCell(int idx, float x, float y, float s) {
  Slot& t = slots[idx];
  if (t.st != S_READY) {
    drawTex(grayTex, x, y, s, s);
    if (t.st == S_FAIL) {   // can't be decoded: distinct from "still loading"
      const int sc = fscale(32);
      textRun("!", x + (s - 8 * sc) * .5f, y + (s - 16 * sc) * .5f, sc, 1);
    }
    return;
  }
  t.use = frameNo;
  float u0 = 0, v0 = 0, u1 = 1, v1 = 1;   // center-crop to a square
  if (t.w > t.h) { float k = (1.f - (float) t.h / t.w) * .5f; u0 = k; u1 = 1.f - k; }
  else if (t.h > t.w) { float k = (1.f - (float) t.w / t.h) * .5f; v0 = k; v1 = 1.f - k; }
  glBindTexture(GL_TEXTURE_2D, t.t);
  quad(x, y, s, s, u0, v0, u1, v1);
}

static void drawSwitch() {
  flushText();   // "!" marks of broken tiles first, so the switch covers them
  float x, y, w, h;
  switchRect(x, y, w, h);
  drawTex(grayTex, x, y, w, h);
  const int sc = fscale(16);
  textRun("sRGB", x + 14 * dp, y + (h - 16.f * sc) * .5f, sc, 4);
  const bool on = colorMode == COLOR_SRGB;
  const float tw = roundf(50 * dp), th = roundf(28 * dp), k = roundf(22 * dp), in = (th - k) * .5f;
  const float tx = x + w - tw - 12 * dp, ty = y + (h - th) * .5f;
  drawTex(on ? onTex : offTex, tx, ty, tw, th);
  drawTex(knobTex, on ? tx + tw - k - in : tx + in, ty + in, k, k);
}

static void drawList() {
  int n = (int) folders.size();
  if (!n) return;
  const float so = listScroll;
  int r0 = std::max(0, (int) floorf(so / rowH));
  int r1 = std::min(n - 1, (int) floorf((so + curH) / rowH));
  const int sc = fscale(18), tx = (int) roundf(16 * dp), maxc = std::max(1, (curW - 2 * tx) / (8 * sc));
  const float th = 16.f * sc;
  for (int r = r0; r <= r1; r++) {
    float y = r * rowH - so;
    textRun(folders[r].name.c_str(), (float) tx, y + (rowH - th) * .5f, sc, maxc);
    drawTex(grayTex, 0, y + rowH - 1, (float) curW, 1);
    const auto& items = folders[r].items;   // warm the first thumbs of visible folders: opening one is instant
    for (int k = 0; k < kWarm && k < (int) items.size(); k++) wantImg(items[k]);
  }
}

static void drawGrid() {
  const auto& items = folders[curFolder].items;
  int n = (int) items.size();
  int rows = (n + cols - 1) / cols;
  if (!rows) return;
  const float so = gridScroll;
  int r0 = std::max(0, (int) floorf(so / pitch));
  int r1 = std::min(rows - 1, (int) floorf((so + curH) / pitch));
  for (int r = r0; r <= r1; r++) {
    for (int c = 0; c < cols; c++) {
      int i = r * cols + c;
      if (i >= n) break;
      drawCell(items[i], gx0 + c * pitch, r * pitch - so, cellSz);
      wantImg(items[i]);
    }
  }
  auto pre = [&](int r) {   // prefetch rows beyond the screen
    if (r < 0 || r >= rows) return;
    for (int c = 0; c < cols; c++) { int i = r * cols + c; if (i < n) wantImg(items[i]); }
  };
  int ahead = 4 + (int) std::min(24.f, scrollVel / pitch * 0.4f);   // look ahead ~0.4 s at the current finger speed
  for (int k = 1; k <= ahead; k++) pre(scrollDir > 0 ? r1 + k : r0 - k);
  for (int k = 1; k <= 2; k++) pre(scrollDir > 0 ? r0 - k : r1 + k);
}

static void drawView() {
  const auto& items = folders[curFolder].items;
  int idx = items[viewPos];
  GLuint t = 0;
  int w = 0, h = 0;
  if (FTex* f = fullFor(idx)) { t = f->t; w = f->w; h = f->h; }
  else if (slots[idx].st == S_READY) { Slot& s = slots[idx]; t = s.t; w = s.w; h = s.h; s.use = frameNo; }
  clampPan();   // also after rotation or when the texture changes
  {   // load timing: ms from a photo becoming current until each sharpness level can be drawn
    static int last = -1, stage; static double t0, scr;
    if (idx != last) { last = idx; t0 = nowMs(); scr = -1; stage = 0; }
    if (stage == 0 && fullFor(idx)) { scr = nowMs() - t0; stage = 1; }
    if (stage == 1 && hiT.t && hiReqIdx == idx) {
      stage = 2;
      struct stat st{}; stat(imgs[idx].path.c_str(), &st);
      if (FILE* f = fopen("/storage/emulated/0/rapide-load.txt", "a")) {
        fprintf(f, "file %.1f MB | screen %.0f ms | zoom-sharp %.0f ms | %dx%d | wait %d decode %d upload %d | progressive %d convert %d | %s\n", st.st_size / 1e6, scr, nowMs() - t0, hiT.w, hiT.h, hiWaitMs.load(), hiDecMs.load(), hiUpMs.load(), progressive(imgs[idx].path.c_str()), (int) (colorMode == COLOR_SRGB), imgs[idx].path.c_str() + imgs[idx].path.rfind('/') + 1);
        fclose(f);
      }
    }
  }
  if (zoom > 1.001f || (!touching && fullFor(idx))) requestHi();   // ready before the first pinch
  if (zoom > 1.001f && hiT.t && hiReqIdx == idx) { t = hiT.t; w = hiT.w; h = hiT.h; }
  if (t && w > 0 && h > 0) {
    float s = std::min((float) curW / w, (float) curH / h) * zoom;
    float dw = w * s, dh = h * s;
    drawTex(t, curW * .5f + panX - dw * .5f, curH * .5f + panY - dh * .5f, dw, dh);
  } else if (slots[idx].bad) {
    const int sc = fscale(16);
    const char* msg = "Can't open this image";
    textRun(msg, (curW - (float) strlen(msg) * 8 * sc) * .5f, (curH - 16.f * sc) * .5f, sc, 64);
  }
  wantImg(idx);
  if (viewPos + 1 < (int) items.size()) wantImg(items[viewPos + 1]);
  if (viewPos > 0) wantImg(items[viewPos - 1]);
  drawSwitch();
}

static void drawStats() {
  static char b[200];
  double now = nowMs();
  if (now - statsLast > 1000) {
    statsLast = now;
    shN = stN; shWorst = stWorst; shDrops = stDrops; shMin = stMin < 1e8 ? stMin : 0;
    stN = stDrops = 0; stWorst = 0; stMin = 1e9;
    snprintf(b, sizeof b, "1st%.0f cpu%.1f tex%d %dfps min%.1f max%.1f drop%d", firstThumb, cpuAvg, (int) resident.size(), shN, shMin, shWorst, shDrops);
    if (shN >= 5) {
      int64_t dn = decN.exchange(0), du = decUs.exchange(0), dm = decMaxUs.exchange(0), un = upN.exchange(0), uu = upUs.exchange(0);
      int64_t fdn = fdN.exchange(0), fdu = fdUs.exchange(0), fdm = fdMaxUs.exchange(0);
      size_t wq = 0, dq = 0;
      {
        std::unique_lock<std::mutex> lk(mu, std::try_to_lock);
        if (lk.owns_lock()) { wq = wanted.size(); dq = done.size(); }
      }
      lg("fps%d min%.1f worst%.1f drops%d | tex%d wantQ%zu doneQ%zu | dec n%lld avg%.1f max%.1f ms | up n%lld avg%.1f ms | lat avg%.1f max%.1f ms | full n%lld avg%.0f max%.0f ms | panel %.0fHz v%d",
         shN, shMin, shWorst, shDrops, (int) resident.size(), wq, dq, (long long) dn, dn ? du / 1000.0 / dn : 0.0, dm / 1000.0,
         (long long) un, un ? uu / 1000.0 / un : 0.0, latN ? latSum / latN : 0.0, latMax, (long long) fdn, fdn ? fdu / 1000.0 / fdn : 0.0, fdm / 1000.0, panelHz, view);
      latSum = latMax = 0; latN = 0; dropLines = 0;
    }
    if (copiedUntil > now) { size_t l = strlen(b); snprintf(b + l, sizeof b - l, " [LOG SAVED]"); }
  }
  const int sc = fscale(12), maxc = std::max(1, (int) ((curW - 8 * dp) / (8 * sc)));
  const int n = std::min((int) strlen(b), maxc);
  ovlW = n * 8.f * sc + 8.f * dp;
  ovlH = 16.f * sc + 4.f * dp;
  drawTex(grayTex, 0, 0, ovlW, ovlH);
  textRun(b, 4 * dp, 2 * dp, sc, maxc);
  flushText();
}

static void frame(int64_t vsyncNs) {
  if (surf == EGL_NO_SURFACE) return;
  // Touch events wait in the input queue until the looper gets to them, which can be right AFTER this vsync callback.
  // Reading the queue here makes every frame draw the newest finger position.
  double t0 = nowMs();
  EGLint w = 0, h = 0;
  eglQuerySurface(dpy, surf, EGL_WIDTH, &w);
  eglQuerySurface(dpy, surf, EGL_HEIGHT, &h);
  if (w != curW || h != curH) { curW = w; curH = h; dirty = true; }
  metrics();

  double pa = nowMs();
  if (needScan) {
    needScan = false;
    if (startScan()) scanStartMs = nowMs();
    else needScan = true;   // one is already walking; go again when it finishes (its wake-up brings us back here)
  }
  applyScan();
  if (drain()) dirty = true;
  if (view != LIST && curFolder >= (int) folders.size()) view = LIST;
  double pb = nowMs();
  if (app->inputQueue) {
    if (touching && (moved || pinching)) {   // give this frame's touch batch up to 4 ms to arrive
      double w0 = nowMs();
      while (AInputQueue_hasEvents(app->inputQueue) <= 0 && nowMs() - w0 < 4) usleep(250);
    }
    inFrameRead = true; app->inputPollSource.process(app, &app->inputPollSource); inFrameRead = false;
    if (AInputQueue_hasEvents(app->inputQueue) > 0) leftN++;
  }
  motionStep(vsyncNs);
  pinchLog(vsyncNs);
  if (!dirty) return;
  dirty = false;
  frameNo++;
  double raw = lastVs ? (vsyncNs - lastVs) / 1e6 : 0;
  {
    lastVs = vsyncNs;
    if (raw > 1 && raw < 50) {
      stN++;
      if (raw < stMin) stMin = raw;
      if (raw > stWorst) stWorst = raw;
      if (stMin < 1e8 && raw > stMin * 1.5 && touching) {
        stDrops++;
        if (dropLines++ < 3)
          lg("DROP %.1fms | prev frame: drain %.1f draw %.1f pub %.1f stats %.1f swap %.1f | v%d touch%d", raw, pDrain, pDraw, pPub, pStat, pSwap, view, (int) touching);
      }
    }
  }
  if (touching && moved) { double l = t0 - evMs; if (l >= 0 && l < 200) { latSum += l; latN++; if (l > latMax) latMax = l; } }
  if (view == VIEW && !touching && (panX_f.dur > 0 || panY_f.dur > 0)) {
    float u = std::max((vsyncNs - panT) / 1e9f, 0.f);
    float nx = panX + step(panX_f, u), ny = panY + step(panY_f, u);
    panX = nx; panY = ny; clampPan(); dirty = true;
    if (panX != nx) panX_f.dur = 0;
    if (panY != ny) panY_f.dur = 0;
  }
  if (view != VIEW) {
    scrollBy(0);   // re-clamp (rotation, rescan)
    if (!touching && flingVel != 0) {   // coast: exact exponential decay, so the distance doesn't depend on frame rate
      float dt = std::min(std::max((float) (raw / 1000.0), 0.f), kFlingMaxDt);
      float d = step(listF, std::max((vsyncNs - listT) / 1e9f, 0.f));
      scrollBy(-d);
      if (dt > 0 && d != 0) flingVel = -d / dt;
      float pos = view == LIST ? listScroll : gridScroll;
      if (listF.dur <= 0 || (flingVel < 0 && pos <= 0) || (flingVel > 0 && pos >= maxScroll()))
        flingVel = 0;   // finished, or hit an edge: stop dead
    }
    float cur = view == LIST ? listScroll : gridScroll;
    scrollVel = (!touching && flingVel != 0) ? fabsf(flingVel)
              : (raw > 1 && raw < 100) ? fabsf(cur - prevScroll) / (float) (raw / 1000.0) : 0.f;
    prevScroll = cur;
  }

  glViewport(0, 0, curW, curH);
  float bg = view == VIEW ? 0.f : 0.06f;
  glClearColor(bg, bg, bg, 1);
  glClear(GL_COLOR_BUFFER_BIT);
  glUseProgram(prog);
  glUniform2f(uScr, (float) curW, (float) curH);

  if (view == LIST) drawList();
  else if (view == GRID) drawGrid();
  else drawView();
  flushText();
  double pc = nowMs();
  publishWanted();
  double pd = nowMs();

  cpuAvg = cpuAvg * 0.9 + (nowMs() - t0) * 0.1;
  double ps = nowMs();
  if (kStats) drawStats();
  double pe = nowMs();
  eglSwapBuffers(dpy, surf);
  pDrain = pb - pa; pDraw = pc - pb; pPub = pd - pc; pStat = pe - ps; pSwap = nowMs() - pe;
  if (touching || flingVel != 0 || panX_f.dur > 0 || panY_f.dur > 0 || !pending.empty()) dirty = true;   // one frame per vsync while a finger is down, the list is coasting, or an upload fence is pending
  viewerTouch = touching && view == VIEW;
  setInteracting(view == VIEW || touching || flingVel != 0 || panX_f.dur > 0 || panY_f.dur > 0);   // no cache warming while viewing
}

static void onVsync(int64_t ns, void*) {
  vsyncPosted = false;
  frame(ns);
  if (dirty && surf != EGL_NO_SURFACE) {
    vsyncPosted = true;
    AChoreographer_postFrameCallback64(AChoreographer_getInstance(), onVsync, nullptr);
  }
}

static void postVsync() {
  if (vsyncPosted) return;
  vsyncPosted = true;
  AChoreographer_postFrameCallback64(AChoreographer_getInstance(), onVsync, nullptr);
}

// ------------------------------------------------------------------ entry
extern "C" void android_main(android_app* a) {
  tStart = nowMs();
  app = a;
  a->onAppCmd = onCmd;
  initSpline();
  a->onInputEvent = onInput;
  mainLooper = ALooper_forThread();
  int dens = AConfiguration_getDensity(a->config);
  if (dens > 0 && dens < 1000) dp = dens / 160.f;

  const std::string base = a->activity->internalDataPath ? a->activity->internalDataPath : "/data/local/tmp";
  // Path-hash keyed. Size, version and color mode are in the name, so thumbs made differently are never reused.
  cacheDirs[COLOR_SRGB] = base + "/c" + std::to_string(kThumb) + "v4-srgb";
  cacheDirs[COLOR_DEVICE_DEFAULT] = base + "/c" + std::to_string(kThumb) + "v4-device";
  settingsPath = base + "/srgb_switch";   // new name: the old setting meant something else
  loadSettings();
  logPath = "/storage/emulated/0/brute-gallery-log.txt";
  for (const std::string& dir : cacheDirs) mkdir(dir.c_str(), 0755);
  idxPath = base + "/index";
  loadIndex();
  purgeT = std::thread(purgeOld, std::vector<std::string>{base + "/t", base + "/t" + std::to_string(kThumb), base + "/c" + std::to_string(kThumb), base + "/c" + std::to_string(kThumb) + "v2", base + "/c" + std::to_string(kThumb) + "v3-srgb", base + "/c" + std::to_string(kThumb) + "v3-device"});   // caches of older builds

  std::vector<std::thread> ws;
  for (int i = 0; i < kWorkers; i++) ws.emplace_back(worker, i);
  AChoreographer_registerRefreshRateCallback(AChoreographer_getInstance(), onRefresh, nullptr);

  while (!a->destroyRequested) {
    int ev;
    android_poll_source* src;
    int timeout = -1;
    while (ALooper_pollOnce(timeout, nullptr, &ev, (void**) &src) >= 0) {
      if (src) src->process(a, src);
      timeout = 0;
    }
    if (a->destroyRequested) break;
    postVsync();   // frame() runs on the next vsync, never on input timing
  }

  AChoreographer_unregisterRefreshRateCallback(AChoreographer_getInstance(), onRefresh, nullptr);
  {
    std::lock_guard<std::mutex> lk(mu);
    quitting = true;
  }
  cv.notify_all();
  cvUp.notify_all();
  for (auto& t : ws) t.join();
  if (upT.joinable()) upT.join();
  if (scanT.joinable()) scanT.join();
  if (purgeT.joinable()) purgeT.join();
  _exit(0);   // all state is static: always start fresh next launch
}
