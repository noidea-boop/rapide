// Brute-force gallery. NativeActivity + GLES3 + AImageDecoder. One file on purpose.
// Folder list -> thumbnail grid -> fullscreen. No animations, no cloud, no Java.
#include <android_native_app_glue.h>
#include <android/imagedecoder.h>
#include <android/bitmap.h>
#include <android/configuration.h>
#include <android/native_window.h>
#include <android/choreographer.h>
#include <EGL/egl.h>
#include <GLES3/gl3.h>
#include <jni.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <android/data_space.h>
#include <atomic>
#include <time.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdarg>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <condition_variable>
#include <dirent.h>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#ifndef EGL_OPENGL_ES3_BIT
#define EGL_OPENGL_ES3_BIT 0x40
#endif

// ------------------------------------------------------------------ tunables
static const bool   kStats    = true;  // overlay: first-thumb time, cpu ms/frame, texture count, and tap-to-copy log
static const int    kThumb    = 320;   // thumbnail short side (px): about one cell at 3 columns on a 1080p screen
static const int    kThumbMax = 1024;  // thumbnail long side cap (px)
static const size_t kMaxTex   = 160;   // GPU thumbnail cache (textures): bigger thumbs, so fewer of them, same memory
static const int    kWorkers  = 3;     // decode threads
static const size_t kDoneCap  = 24;    // decoded-but-not-uploaded cap
static const int    kWarm     = 12;    // folder list: pre-decode this many thumbs per visible folder
static const float  kMaxZoom  = 8.f;   // viewer: pinch zoom limit (multiple of the fit-to-screen size)
static const float  kMinZoomFree = 0.6f, kMaxZoomFree = 10.f;   // viewer: while the fingers are down the zoom may go this far past 1..kMaxZoom; it glides back on release
static const float  kDoubleTapZoom = 3.f;    // viewer: double-tap zooms to this multiple of the fit size
static const bool   kHiMips    = false;  // viewer: mipmaps for the hi-res zoom texture. Off: no GPU job when it arrives (that job stalled one frame); the texture is then only shown at 2x downscale or less
static const int64_t kHi      = 1LL << 62;   // tag on an id: this decode is the high-resolution one for zooming

static double nowMs() {
  timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}

// ------------------------------------------------------------------ data
struct Img { int64_t id; std::string path; int64_t mt; };
struct Folder { std::string name; std::vector<int> items; };   // items: indexes into imgs
struct ScanRes { std::vector<Img> imgs; std::vector<Folder> folders; };
struct Job { int64_t id = 0; std::string path; int64_t mt = 0; };
struct Res { int64_t id = 0; int w = 0, h = 0; bool full = false; std::vector<uint8_t> px; };
struct Rdy { int64_t id; GLuint t; int w, h; bool full; };   // uploaded texture, handed back to main   // w == 0 -> failed
struct FullReq { int64_t id = 0; std::string path; int w = 0, h = 0; };
struct FTex { GLuint t; int w, h, pos; };   // screen-sized decode of one photo, pos = index in its folder
struct Tex { GLuint t; int w, h; uint32_t use; };
struct TextTex { GLuint t = 0; int w = 0, h = 0; };
struct NamePx { int w = 0, h = 0; std::vector<uint8_t> px; };   // text rendered to premultiplied RGBA, tightly packed

static android_app* app;
static JNIEnv* env;            // main thread only
static jobject act;
static ALooper* mainLooper;
static float dp = 2.6f;
static double tStart, firstThumb, cpuAvg;
static bool dirty = true, permitted, requested, needScan, scanned;

static std::vector<Img> imgs;          // main thread only
static std::vector<Folder> folders;    // main thread only

// shared with worker threads (guarded by mu)
static std::mutex mu;
static std::condition_variable cv;
static std::deque<Job> wanted;
static std::vector<Job> warmList;             // every image: workers fill the disk cache in idle time
static size_t warmPos;
static std::string cacheDir;
static std::unordered_set<int64_t> pending;   // picked up by a worker, not yet uploaded
static std::deque<Res> done;                  // decoded, waiting for the upload thread
static std::vector<Rdy> ready;                // uploaded, waiting for main to adopt
static std::vector<GLuint> trash;             // textures main wants deleted (by upload thread)
static std::condition_variable cvUp;
static std::deque<FullReq> fullQ;                // screen-sized decodes wanted by the viewer: current first, then neighbours
static std::unordered_set<int64_t> fullPending;
static bool quitting, scanning, scanReady;
static ScanRes scanRes;

// view state
enum { LIST, GRID, VIEW };
static int view = LIST, curFolder, viewPos, scrollDir = 1;
static float listScroll, gridScroll, vel;
static bool fling, touching, vsyncPosted;
static bool moved;   // this touch has travelled past the slop
static int64_t lastVs;   // vsync time of the previous drawn frame (ns)
static int curW, curH, cols = 3;
static float gap = 2, cellSz = 100, pitch = 102, rowH = 160, gx0;   // all whole pixels: see metrics()

// GL state
static EGLDisplay dpy = EGL_NO_DISPLAY;
static EGLSurface surf = EGL_NO_SURFACE;
static EGLContext ctx = EGL_NO_CONTEXT, ctx2 = EGL_NO_CONTEXT;
static EGLSurface pb = EGL_NO_SURFACE;
static std::atomic<int> upState{0};   // upload thread: 0 starting, 1 ok, 2 failed (main uploads inline)
static std::thread upT;
static EGLConfig cfg;
static GLuint prog, grayTex;
static GLint uRect, uUV, uScr;
static std::unordered_map<int64_t, FTex> fulls;      // main thread only
static std::unordered_map<int64_t, int> fullPos;
static double fullReqT;
static int viewDir = 1;
// viewer zoom: zoom = multiple of the fit-to-screen size, pan = offset of the image centre from the screen centre (px)
static float zoom = 1, panX, panY;
static FTex hiT{0, 0, 0, 0};     // high-resolution decode of the current photo, used while zoomed (main thread only)
static int64_t hiReqId = -1;     // photo the hi-res decode was already requested for
static int hiCap = 4096;         // long-side cap of the hi-res decode (lowered to GL_MAX_TEXTURE_SIZE if smaller)
static bool panFling, zAnim;     // pan momentum running / double-tap zoom glide running
static float pfX0, pfY0, pfDX, pfDY, pfDur;   // pan momentum: start pan, total travel, duration (s)
static int64_t pfT0;                          // pan momentum: lift-off time (ns, input clock = vsync clock)
static double zaT0;   // zoom glide start on the vsync clock (s); -1 = set from the first frame that runs it
static int pinchFr, pinchHeld;    // pinch diagnostics: frames drawn during a pinch / frames where no newer finger sample existed
static double pinchWorst;         // pinch diagnostics: longest gap between two drawn frames during a pinch (ms)
static bool pinching, zaSettle;                     // two fingers are on the photo / the zoom glide is a settle back into bounds
static float pgx, pgy, pgz;       // pinch speed, smoothed: midpoint px/s (x, y) and d(ln zoom)/dt per s. Frozen when the pinch ends
static double pgT = -1, curSt;    // pgT: sample time of the previous pinch step (-1 = none yet); curSt: sample time of the step being applied
static bool zGlide;               // momentum after a pinch is running
static float pinchX, pinchY;                         // midpoint of the two fingers
static float sZ0, sZ1, sPx0, sPy0, sPx1, sPy1;       // settle: start and target zoom/pan
static double lastTapT;         // time of the previous tap in the viewer (double-tap detection), 0 = none
static float lastTapX, lastTapY;
static std::atomic<int64_t> fdN{0}, fdUs{0}, fdMaxUs{0};
static uint32_t frameNo;
static std::unordered_map<int64_t, Tex> tex;
static std::unordered_set<int64_t> failed;
static std::unordered_map<std::string, TextTex> names;   // folder name -> text texture (main thread only)
static std::unordered_map<std::string, NamePx> namePx;   // folder name -> pixels rendered by the scan thread, not uploaded yet (guarded by mu)
static std::atomic<bool> namesPending{false};   // the scan thread is still rendering folder names
static TextTex statsT, msgT;
static std::string msgS;
static std::vector<int> wantIdx;

// diagnostics (tap the stats overlay to copy the log to the clipboard)
static const int kLogLines = 400, kLogLen = 220;
static char logRing[kLogLines][kLogLen];   // fixed ring: no allocation per line (main thread only)
static int logHead, logCnt;
static std::atomic<int64_t> decN{0}, decUs{0}, decMaxUs{0}, upN{0}, upUs{0};
static double pDrain, pDraw, pPub, pStat, pSwap;     // phase times of the previous frame (ms)
static double latSum, latMax, evMs, statsLast, copiedUntil, panelHz = 60;
static int latN, dropLines;
static bool ignoreTouch, sideTouch, caught;   // caught: this touch stopped a moving list, so it is a brake, not a tap

static void logf(const char* fmt, ...) {
  char* b = logRing[(logHead + logCnt) % kLogLines];
  if (logCnt == kLogLines) logHead = (logHead + 1) % kLogLines; else logCnt++;   // about 6 minutes of per-second stats lines, so startup lines (scan timing) are still there
  int n = snprintf(b, kLogLen, "%6.1fs ", (nowMs() - tStart) / 1000.0);
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(b + n, kLogLen - n, fmt, ap);
  va_end(ap);
}

// ------------------------------------------------------------------ utf
static std::string toUtf8(const jchar* s, int n) {
  std::string o;
  o.reserve(n);
  for (int i = 0; i < n; i++) {
    uint32_t c = s[i];
    if (c >= 0xD800 && c < 0xDC00 && i + 1 < n && s[i + 1] >= 0xDC00 && s[i + 1] < 0xE000)
      c = 0x10000 + ((c - 0xD800) << 10) + (s[++i] - 0xDC00);
    if (c < 0x80) {
      o += (char)c;
    } else if (c < 0x800) {
      o += (char)(0xC0 | (c >> 6));
      o += (char)(0x80 | (c & 63));
    } else if (c < 0x10000) {
      o += (char)(0xE0 | (c >> 12));
      o += (char)(0x80 | ((c >> 6) & 63));
      o += (char)(0x80 | (c & 63));
    } else {
      o += (char)(0xF0 | (c >> 18));
      o += (char)(0x80 | ((c >> 12) & 63));
      o += (char)(0x80 | ((c >> 6) & 63));
      o += (char)(0x80 | (c & 63));
    }
  }
  return o;
}

static std::u16string toUtf16(const std::string& s) {
  std::u16string o;
  size_t i = 0;
  while (i < s.size()) {
    uint32_t c = (uint8_t)s[i++];
    int n = c < 0x80 ? 0 : c < 0xE0 ? 1 : c < 0xF0 ? 2 : 3;
    if (n) c &= (0x3Fu >> n);
    while (n-- > 0 && i < s.size()) c = (c << 6) | ((uint8_t)s[i++] & 0x3F);
    if (c >= 0x10000) {
      c -= 0x10000;
      o += (char16_t)(0xD800 + (c >> 10));
      o += (char16_t)(0xDC00 + (c & 0x3FF));
    } else {
      o += (char16_t)c;
    }
  }
  return o;
}

// ------------------------------------------------------------------ JNI
static const char* permName() {
  return app->activity->sdkVersion >= 33 ? "android.permission.READ_MEDIA_IMAGES"
                                         : "android.permission.READ_EXTERNAL_STORAGE";
}

static bool hasPerm() {
  env->PushLocalFrame(16);
  jclass ac = env->GetObjectClass(act);
  jstring s = env->NewStringUTF(permName());
  jint r = env->CallIntMethod(act, env->GetMethodID(ac, "checkSelfPermission", "(Ljava/lang/String;)I"), s);
  if (env->ExceptionCheck()) { env->ExceptionClear(); r = -1; }
  env->PopLocalFrame(nullptr);
  return r == 0;
}

static void requestPerm() {
  env->PushLocalFrame(16);
  jclass ac = env->GetObjectClass(act);
  jclass sc = env->FindClass("java/lang/String");
  jobjectArray arr = env->NewObjectArray(1, sc, env->NewStringUTF(permName()));
  env->CallVoidMethod(act, env->GetMethodID(ac, "requestPermissions", "([Ljava/lang/String;I)V"), arr, 1);
  if (env->ExceptionCheck()) env->ExceptionClear();
  env->PopLocalFrame(nullptr);
}

// Query MediaStore: only _id and _data. Folder = parent directory of the path.
static ScanRes scan(JNIEnv* e) {
  ScanRes out;
  e->PushLocalFrame(64);
  jclass ac = e->GetObjectClass(act);
  jclass sc = e->FindClass("java/lang/String");
  jclass mc = e->FindClass("android/provider/MediaStore$Images$Media");
  jobject uri = e->GetStaticObjectField(mc, e->GetStaticFieldID(mc, "EXTERNAL_CONTENT_URI", "Landroid/net/Uri;"));
  jobject cr = e->CallObjectMethod(act, e->GetMethodID(ac, "getContentResolver", "()Landroid/content/ContentResolver;"));
  jclass crc = e->FindClass("android/content/ContentResolver");
  jobjectArray proj = e->NewObjectArray(3, sc, nullptr);
  e->SetObjectArrayElement(proj, 0, e->NewStringUTF("_id"));
  e->SetObjectArrayElement(proj, 1, e->NewStringUTF("_data"));
  e->SetObjectArrayElement(proj, 2, e->NewStringUTF("date_modified"));
  jmethodID q = e->GetMethodID(crc, "query",
      "(Landroid/net/Uri;[Ljava/lang/String;Ljava/lang/String;[Ljava/lang/String;Ljava/lang/String;)Landroid/database/Cursor;");
  jobject cur = e->CallObjectMethod(cr, q, uri, proj, (jobject) nullptr, (jobject) nullptr,
                                    e->NewStringUTF("date_modified DESC"));
  if (e->ExceptionCheck()) { e->ExceptionClear(); cur = nullptr; }
  if (!cur) { e->PopLocalFrame(nullptr); return out; }

  jclass cc = e->FindClass("android/database/Cursor");
  jmethodID next = e->GetMethodID(cc, "moveToNext", "()Z");
  jmethodID getL = e->GetMethodID(cc, "getLong", "(I)J");
  jmethodID getS = e->GetMethodID(cc, "getString", "(I)Ljava/lang/String;");
  jmethodID closeM = e->GetMethodID(cc, "close", "()V");

  std::unordered_map<std::string, int> fm;
  while (e->CallBooleanMethod(cur, next)) {
    jstring js = (jstring) e->CallObjectMethod(cur, getS, 1);
    if (!js) continue;
    const jchar* ch = e->GetStringChars(js, nullptr);
    std::string p = toUtf8(ch, e->GetStringLength(js));
    e->ReleaseStringChars(js, ch);
    e->DeleteLocalRef(js);
    size_t sl = p.rfind('/');
    if (sl == std::string::npos) continue;
    std::string dir = p.substr(0, sl);
    int fi;
    auto it = fm.find(dir);
    if (it == fm.end()) {
      fi = (int) out.folders.size();
      fm.emplace(dir, fi);
      size_t s2 = dir.rfind('/');
      out.folders.push_back(Folder{dir.substr(s2 == std::string::npos ? 0 : s2 + 1), {}});
    } else {
      fi = it->second;
    }
    int idx = (int) out.imgs.size();
    out.folders[fi].items.push_back(idx);
    int64_t iid = e->CallLongMethod(cur, getL, 0), imt = e->CallLongMethod(cur, getL, 2);
    out.imgs.push_back(Img{iid, std::move(p), imt});
  }
  e->CallVoidMethod(cur, closeM);
  if (e->ExceptionCheck()) e->ExceptionClear();
  e->PopLocalFrame(nullptr);
  return out;
}

// MediaStore's change counter for the main storage volume (API 30+): it only goes up when media is added, removed or
// edited, and reading it is one cheap call. -1 = unknown (then we always scan).
static int64_t lastGen = -1, pendingGen = -1;   // lastGen: generation of the library we hold; pendingGen: of the scan in flight (main thread only)
static double scanMs;        // how long the last MediaStore query took on the scan thread (guarded by mu)
static double scanStartMs;   // when the scan in flight was started (main thread only)
static int64_t mediaGen() {
  int64_t g = -1;
  env->PushLocalFrame(16);
  jclass mc = env->FindClass("android/provider/MediaStore");
  jmethodID m = mc ? env->GetStaticMethodID(mc, "getGeneration", "(Landroid/content/Context;Ljava/lang/String;)J") : nullptr;
  if (env->ExceptionCheck()) { env->ExceptionClear(); m = nullptr; }
  if (m) {
    g = env->CallStaticLongMethod(mc, m, act, env->NewStringUTF("external_primary"));
    if (env->ExceptionCheck()) { env->ExceptionClear(); g = -1; }
  }
  env->PopLocalFrame(nullptr);
  return g;
}

static bool renderTextPixels(JNIEnv* e, const std::string& utf8, float px, NamePx& out);

static bool startScan() {
  {
    std::lock_guard<std::mutex> lk(mu);
    if (scanning) return false;
    scanning = true;
  }
  std::thread([] {
    JNIEnv* e = nullptr;
    JavaVM* vm = app->activity->vm;
    vm->AttachCurrentThread(&e, nullptr);
    double s0 = nowMs();
    ScanRes r = scan(e);
    double sm = nowMs() - s0;
    std::vector<std::string> todo;   // folder names to render after the result is handed over
    todo.reserve(r.folders.size());
    for (const Folder& f : r.folders) todo.push_back(f.name);
    namesPending = true;
    {
      std::lock_guard<std::mutex> lk(mu);
      scanRes = std::move(r);
      scanMs = sm;
      scanReady = true;
      scanning = false;
    }
    ALooper_wake(mainLooper);
    // Folder names are rendered here, off the main thread, in list order; drawList only uploads the finished pixels.
    // (Rendering them on the main thread through JNI is what used to cost a hitch per new row while scrolling.)
    for (const std::string& nm : todo) {
      {
        std::lock_guard<std::mutex> lk(mu);
        if (namePx.count(nm)) continue;
      }
      NamePx np;
      if (!renderTextPixels(e, nm, 18 * dp, np)) continue;
      std::lock_guard<std::mutex> lk(mu);
      namePx.emplace(nm, std::move(np));
    }
    namesPending = false;
    ALooper_wake(mainLooper);   // rows that were waiting for a name can be drawn now
    vm->DetachCurrentThread();
  }).detach();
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

static GLuint newTex() {
  GLuint t;
  glGenTextures(1, &t);
  glBindTexture(GL_TEXTURE_2D, t);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
  return t;
}

static GLuint upload(const Res& r, GLuint t) {
  if (!t) t = newTex(); else glBindTexture(GL_TEXTURE_2D, t);
  glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, r.w, r.h, 0, GL_RGBA, GL_UNSIGNED_BYTE, r.px.data());
  return t;
}

static void initGL() {
  GLuint vs = glCreateShader(GL_VERTEX_SHADER), fs = glCreateShader(GL_FRAGMENT_SHADER);
  glShaderSource(vs, 1, &VS, nullptr);
  glCompileShader(vs);
  glShaderSource(fs, 1, &FS, nullptr);
  glCompileShader(fs);
  prog = glCreateProgram();
  glAttachShader(prog, vs);
  glAttachShader(prog, fs);
  glLinkProgram(prog);
  glUseProgram(prog);
  uRect = glGetUniformLocation(prog, "uRect");
  uUV = glGetUniformLocation(prog, "uUV");
  uScr = glGetUniformLocation(prog, "uScr");
  glUniform1i(glGetUniformLocation(prog, "uTex"), 0);
  glBlendFunc(GL_ONE, GL_ONE_MINUS_SRC_ALPHA);   // text bitmaps are premultiplied
  grayTex = newTex();
  const uint8_t g[4] = {42, 42, 42, 255};
  glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 1, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, g);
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

// Text via android.graphics (system fonts, fallbacks, emoji for free).
// renderTextPixels needs only a JNIEnv, so it can run on any attached thread: folder names are rendered on the scan
// thread right after a scan, and the main thread then only uploads the finished pixels (see names / namePx).
static bool renderTextPixels(JNIEnv* e, const std::string& utf8, float px, NamePx& out) {
  bool ok = false;
  e->PushLocalFrame(32);
  std::u16string u = toUtf16(utf8);
  jstring js = e->NewString((const jchar*) u.data(), (jsize) u.size());
  jclass pc = e->FindClass("android/graphics/Paint");
  jobject p = e->NewObject(pc, e->GetMethodID(pc, "<init>", "(I)V"), 1);   // ANTI_ALIAS_FLAG
  e->CallVoidMethod(p, e->GetMethodID(pc, "setTextSize", "(F)V"), px);
  e->CallVoidMethod(p, e->GetMethodID(pc, "setColor", "(I)V"), (jint) 0xFFFFFFFF);
  float tw = e->CallFloatMethod(p, e->GetMethodID(pc, "measureText", "(Ljava/lang/String;)F"), js);
  float asc = e->CallFloatMethod(p, e->GetMethodID(pc, "ascent", "()F"));
  float desc = e->CallFloatMethod(p, e->GetMethodID(pc, "descent", "()F"));
  int w = std::max(1, std::min(4096, (int) ceilf(tw) + 2));
  int h = std::max(1, (int) ceilf(desc - asc) + 2);
  jclass bc = e->FindClass("android/graphics/Bitmap");
  jclass cc = e->FindClass("android/graphics/Bitmap$Config");
  jobject conf = e->GetStaticObjectField(cc, e->GetStaticFieldID(cc, "ARGB_8888", "Landroid/graphics/Bitmap$Config;"));
  jobject bmp = e->CallStaticObjectMethod(bc,
      e->GetStaticMethodID(bc, "createBitmap", "(IILandroid/graphics/Bitmap$Config;)Landroid/graphics/Bitmap;"), w, h, conf);
  jclass cvc = e->FindClass("android/graphics/Canvas");
  jobject cv_ = e->NewObject(cvc, e->GetMethodID(cvc, "<init>", "(Landroid/graphics/Bitmap;)V"), bmp);
  e->CallVoidMethod(cv_, e->GetMethodID(cvc, "drawText", "(Ljava/lang/String;FFLandroid/graphics/Paint;)V"),
                    js, 1.0f, 1.0f - asc, p);
  AndroidBitmapInfo bi;
  void* pix = nullptr;
  if (AndroidBitmap_getInfo(e, bmp, &bi) == 0 && AndroidBitmap_lockPixels(e, bmp, &pix) == 0) {
    out.w = w;
    out.h = h;
    out.px.resize((size_t) w * h * 4);
    for (int y = 0; y < h; y++) memcpy(out.px.data() + (size_t) y * w * 4, (const uint8_t*) pix + (size_t) y * bi.stride, (size_t) w * 4);
    AndroidBitmap_unlockPixels(e, bmp);
    ok = true;
  }
  e->CallVoidMethod(bmp, e->GetMethodID(bc, "recycle", "()V"));
  if (e->ExceptionCheck()) e->ExceptionClear();
  e->PopLocalFrame(nullptr);
  return ok;
}

static TextTex uploadText(const NamePx& p) {   // GL thread only
  TextTex r;
  r.t = newTex();
  glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, p.w, p.h, 0, GL_RGBA, GL_UNSIGNED_BYTE, p.px.data());
  r.w = p.w;
  r.h = p.h;
  return r;
}

static TextTex makeText(const std::string& utf8, float px) {   // main thread, on demand (messages, names not prerendered yet)
  NamePx p;
  if (!renderTextPixels(env, utf8, px, p)) return TextTex();
  return uploadText(p);
}

// ------------------------------------------------------------------ native overlay text (no JNI, no Java objects, no GC)
// Classic 5x7 ASCII font, one byte per column (bit 0 = top row), characters 32..126.
static const uint8_t kFont5x7[95][5] = {
{0x00,0x00,0x00,0x00,0x00},{0x00,0x00,0x5F,0x00,0x00},{0x00,0x07,0x00,0x07,0x00},{0x14,0x7F,0x14,0x7F,0x14},
{0x24,0x2A,0x7F,0x2A,0x12},{0x23,0x13,0x08,0x64,0x62},{0x36,0x49,0x55,0x22,0x50},{0x00,0x05,0x03,0x00,0x00},
{0x00,0x1C,0x22,0x41,0x00},{0x00,0x41,0x22,0x1C,0x00},{0x14,0x08,0x3E,0x08,0x14},{0x08,0x08,0x3E,0x08,0x08},
{0x00,0x50,0x30,0x00,0x00},{0x08,0x08,0x08,0x08,0x08},{0x00,0x60,0x60,0x00,0x00},{0x20,0x10,0x08,0x04,0x02},
{0x3E,0x51,0x49,0x45,0x3E},{0x00,0x42,0x7F,0x40,0x00},{0x42,0x61,0x51,0x49,0x46},{0x21,0x41,0x45,0x4B,0x31},
{0x18,0x14,0x12,0x7F,0x10},{0x27,0x45,0x45,0x45,0x39},{0x3C,0x4A,0x49,0x49,0x30},{0x01,0x71,0x09,0x05,0x03},
{0x36,0x49,0x49,0x49,0x36},{0x06,0x49,0x49,0x29,0x1E},{0x00,0x36,0x36,0x00,0x00},{0x00,0x56,0x36,0x00,0x00},
{0x08,0x14,0x22,0x41,0x00},{0x14,0x14,0x14,0x14,0x14},{0x00,0x41,0x22,0x14,0x08},{0x02,0x01,0x51,0x09,0x06},
{0x32,0x49,0x79,0x41,0x3E},{0x7E,0x11,0x11,0x11,0x7E},{0x7F,0x49,0x49,0x49,0x36},{0x3E,0x41,0x41,0x41,0x22},
{0x7F,0x41,0x41,0x22,0x1C},{0x7F,0x49,0x49,0x49,0x41},{0x7F,0x09,0x09,0x09,0x01},{0x3E,0x41,0x49,0x49,0x7A},
{0x7F,0x08,0x08,0x08,0x7F},{0x00,0x41,0x7F,0x41,0x00},{0x20,0x40,0x41,0x3F,0x01},{0x7F,0x08,0x14,0x22,0x41},
{0x7F,0x40,0x40,0x40,0x40},{0x7F,0x02,0x0C,0x02,0x7F},{0x7F,0x04,0x08,0x10,0x7F},{0x3E,0x41,0x41,0x41,0x3E},
{0x7F,0x09,0x09,0x09,0x06},{0x3E,0x41,0x51,0x21,0x5E},{0x7F,0x09,0x19,0x29,0x46},{0x46,0x49,0x49,0x49,0x31},
{0x01,0x01,0x7F,0x01,0x01},{0x3F,0x40,0x40,0x40,0x3F},{0x1F,0x20,0x40,0x20,0x1F},{0x3F,0x40,0x38,0x40,0x3F},
{0x63,0x14,0x08,0x14,0x63},{0x07,0x08,0x70,0x08,0x07},{0x61,0x51,0x49,0x45,0x43},{0x00,0x7F,0x41,0x41,0x00},
{0x02,0x04,0x08,0x10,0x20},{0x00,0x41,0x41,0x7F,0x00},{0x04,0x02,0x01,0x02,0x04},{0x40,0x40,0x40,0x40,0x40},
{0x00,0x01,0x02,0x04,0x00},{0x20,0x54,0x54,0x54,0x78},{0x7F,0x48,0x44,0x44,0x38},{0x38,0x44,0x44,0x44,0x20},
{0x38,0x44,0x44,0x48,0x7F},{0x38,0x54,0x54,0x54,0x18},{0x08,0x7E,0x09,0x01,0x02},{0x0C,0x52,0x52,0x52,0x3E},
{0x7F,0x08,0x04,0x04,0x78},{0x00,0x44,0x7D,0x40,0x00},{0x20,0x40,0x44,0x3D,0x00},{0x7F,0x10,0x28,0x44,0x00},
{0x00,0x41,0x7F,0x40,0x00},{0x7C,0x04,0x18,0x04,0x78},{0x7C,0x08,0x04,0x04,0x78},{0x38,0x44,0x44,0x44,0x38},
{0x7C,0x14,0x14,0x14,0x08},{0x08,0x14,0x14,0x18,0x7C},{0x7C,0x08,0x04,0x04,0x08},{0x48,0x54,0x54,0x54,0x20},
{0x04,0x3F,0x44,0x40,0x20},{0x3C,0x40,0x40,0x20,0x7C},{0x1C,0x20,0x40,0x20,0x1C},{0x3C,0x40,0x30,0x40,0x3C},
{0x44,0x28,0x10,0x28,0x44},{0x0C,0x50,0x50,0x50,0x3C},{0x44,0x64,0x54,0x4C,0x44},{0x00,0x08,0x36,0x41,0x00},
{0x00,0x00,0x7F,0x00,0x00},{0x00,0x41,0x36,0x08,0x00},{0x10,0x08,0x08,0x10,0x08}};

// ASCII text on a dark background, drawn into a CPU buffer and uploaded into t (created if 0). ~20 us for the overlay line.
static TextTex makeTextNative(const char* str, int scale, GLuint t) {
  static std::vector<uint32_t> buf;
  const int n = (int) strlen(str), pad = 2 * scale;
  TextTex r;
  r.w = pad * 2 + n * 6 * scale - scale;
  r.h = pad * 2 + 7 * scale;
  buf.assign((size_t) r.w * r.h, 0xFF2A2A2Au);   // RGBA bytes 42,42,42,255: same grey as grayTex
  for (int i = 0; i < n; i++) {
    unsigned c = (unsigned char) str[i];
    if (c < 32 || c > 126) c = '?';
    const uint8_t* g = kFont5x7[c - 32];
    for (int col = 0; col < 5; col++)
      for (int row = 0; row < 7; row++) {
        if (!((g[col] >> row) & 1)) continue;
        int x0 = pad + (i * 6 + col) * scale, y0 = pad + row * scale;
        for (int dy = 0; dy < scale; dy++)
          for (int dx = 0; dx < scale; dx++) buf[(size_t) (y0 + dy) * r.w + x0 + dx] = 0xFFFFFFFFu;
      }
  }
  if (!t) t = newTex(); else glBindTexture(GL_TEXTURE_2D, t);
  glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, r.w, r.h, 0, GL_RGBA, GL_UNSIGNED_BYTE, buf.data());
  r.t = t;
  return r;
}

static void freeText(TextTex& t) {
  if (t.t) glDeleteTextures(1, &t.t);
  t = TextTex();
}

static void clearNames() {
  for (auto& kv : names) glDeleteTextures(1, &kv.second.t);
  names.clear();
}

// ------------------------------------------------------------------ upload thread
static void processUp(Res& r, std::vector<Rdy>& out) {
  Rdy o{r.id, 0, r.w, r.h, r.full};
  if (r.w > 0) {
    o.t = upload(r, 0);
    if ((r.id & kHi) && kHiMips) {   // hi-res zoom texture: mipmaps, so it still looks right when shown smaller than its size
      glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
      glGenerateMipmap(GL_TEXTURE_2D);
    }
  }
  out.push_back(o);
  std::vector<uint8_t>().swap(r.px);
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
    for (Res& r : batch) processUp(r, out);
    batch.clear();
    if (!out.empty()) {
      glFinish();      // contents must be visible to the main context before it draws them
      upN += (int64_t) nb; upUs += (int64_t) ((nowMs() - u0) * 1000);
      { std::lock_guard<std::mutex> lk(mu); for (auto& o : out) ready.push_back(o); }
      out.clear();
      ALooper_wake(mainLooper);
    }
  }
}

// Highest refresh rate the panel supports (Display.getSupportedModes). Asking for a rate the panel
// can't do (e.g. 120 on a 90 Hz screen) can make the system fall back to 60.
static float maxHz() {
  float best = 60.f;
  env->PushLocalFrame(32);
  jclass ac = env->GetObjectClass(act);
  jobject wm = env->CallObjectMethod(act, env->GetMethodID(ac, "getWindowManager", "()Landroid/view/WindowManager;"));
  if (!env->ExceptionCheck() && wm) {
    jobject d = env->CallObjectMethod(wm, env->GetMethodID(env->GetObjectClass(wm), "getDefaultDisplay", "()Landroid/view/Display;"));
    if (!env->ExceptionCheck() && d) {
      jclass dc = env->GetObjectClass(d);
      jobjectArray modes = (jobjectArray) env->CallObjectMethod(d, env->GetMethodID(dc, "getSupportedModes", "()[Landroid/view/Display$Mode;"));
      if (!env->ExceptionCheck() && modes) {
        jclass mc = env->FindClass("android/view/Display$Mode");
        jmethodID gr = env->GetMethodID(mc, "getRefreshRate", "()F");
        int n = env->GetArrayLength(modes);
        for (int i = 0; i < n; i++) {
          jobject m = env->GetObjectArrayElement(modes, i);
          float hz = env->CallFloatMethod(m, gr);
          if (hz > best && hz <= 240.f) best = hz;
          env->DeleteLocalRef(m);
        }
      }
    }
  }
  if (env->ExceptionCheck()) env->ExceptionClear();
  env->PopLocalFrame(nullptr);
  return best;
}

// ------------------------------------------------------------------ EGL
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
  panelHz = maxHz();
  ANativeWindow_setFrameRate(w, (float) panelHz, ANATIVEWINDOW_FRAME_RATE_COMPATIBILITY_DEFAULT);   // ask for the high refresh rate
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
static bool decodeFile(const std::string& path, bool thumb, int maxW, int maxH, Res& r) {
  int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) return false;
  AImageDecoder* d = nullptr;
  bool ok = false;
  if (AImageDecoder_createFromFd(fd, &d) == ANDROID_IMAGE_DECODER_SUCCESS) {
    const AImageDecoderHeaderInfo* hi = AImageDecoder_getHeaderInfo(d);
    int w = AImageDecoderHeaderInfo_getWidth(hi), h = AImageDecoderHeaderInfo_getHeight(hi);
    if (w > 0 && h > 0) {
      float s = thumb ? std::min((float) kThumb / std::min(w, h), (float) kThumbMax / std::max(w, h))
                      : std::min((float) maxW / w, (float) maxH / h);
      int tw = w, th = h;
      if (s < 1.f) {
        tw = std::max(1, (int) lroundf(w * s));
        th = std::max(1, (int) lroundf(h * s));
        if (AImageDecoder_setTargetSize(d, tw, th) != ANDROID_IMAGE_DECODER_SUCCESS) { tw = w; th = h; }
      }
      size_t stride = AImageDecoder_getMinimumStride(d);
      r.px.resize(stride * th);
      if (AImageDecoder_decodeImage(d, r.px.data(), stride, r.px.size()) == ANDROID_IMAGE_DECODER_SUCCESS) {
        r.w = tw;
        r.h = th;
        ok = true;
      }
    }
    AImageDecoder_delete(d);
  }
  close(fd);
  if (!ok) { r.w = r.h = 0; r.px.clear(); }
  return ok;
}

// Disk thumbnail cache: small JPEGs (about 15 KB each) in the app's private dir, keyed by id + mtime.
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

static void writeCache(const std::string& path, const Res& r) {
  if (r.w <= 0 || r.px.size() < (size_t) r.w * r.h * 4) return;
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
  int rc = AndroidBitmap_compress(&bi, ADATASPACE_SRGB, r.px.data(), ANDROID_BITMAP_COMPRESS_FORMAT_JPEG, 85, &w, wcb);
  close(fd);
  if (rc == ANDROID_BITMAP_RESULT_SUCCESS && w.ok) rename(tmp.c_str(), path.c_str());
  else unlink(tmp.c_str());
}

// Deletes the thumbnail cache of an earlier build (different size) in the background.
static void purgeOldCache(std::string dir) {
  setpriority(PRIO_PROCESS, gettid(), 19);
  DIR* d = opendir(dir.c_str());
  if (!d) return;
  while (dirent* e = readdir(d)) {
    if (e->d_name[0] == '.') continue;
    unlink((dir + "/" + e->d_name).c_str());
  }
  closedir(d);
  rmdir(dir.c_str());
}

static std::string cachePath(const Job& j) {
  return cacheDir + "/" + std::to_string((long long) j.id) + "_" + std::to_string((long long) j.mt) + ".j";
}

static bool decodeThumb(const Job& j, Res& r) {
  std::string cp = cachePath(j);
  if (decodeFile(cp, false, 16384, 16384, r)) return true;   // cache hit: tiny file, no scaling
  if (!decodeFile(j.path, true, 0, 0, r)) return false;
  writeCache(cp, r);
  return true;
}

static void worker(int idx) {
  setpriority(PRIO_PROCESS, gettid(), 10);   // never compete with the UI thread
  const bool warmer = idx < 2;               // two workers fill the cache while nothing else is wanted
  for (;;) {
    Job j;
    FullReq fr;
    bool full = false, warm = false;
    {
      std::unique_lock<std::mutex> lk(mu);
      cv.wait(lk, [&] {
        return quitting || !fullQ.empty() || (!wanted.empty() && done.size() < kDoneCap) || (warmer && warmPos < warmList.size());
      });
      if (quitting) return;
      if (!fullQ.empty()) {
        fr = std::move(fullQ.front());
        fullQ.pop_front();
        fullPending.insert(fr.id);
        full = true;
      } else if (!wanted.empty() && done.size() < kDoneCap) {
        j = std::move(wanted.front());
        wanted.pop_front();
        pending.insert(j.id);
      } else {
        j = warmList[warmPos++];
        warm = true;
      }
    }
    if (warm) {
      std::string cp = cachePath(j);
      struct stat st;
      if (stat(cp.c_str(), &st) != 0) {
        Res w;
        if (decodeFile(j.path, true, 0, 0, w)) writeCache(cp, w);
      }
      continue;
    }
    Res r;
    if (full) {
      r.id = fr.id;
      r.full = true;
      double d0 = nowMs();
      decodeFile(fr.path, false, fr.w, fr.h, r);
      int64_t us = (int64_t) ((nowMs() - d0) * 1000);
      fdN++; fdUs += us;
      int64_t m = fdMaxUs.load();
      while (us > m && !fdMaxUs.compare_exchange_weak(m, us)) {}
    } else {
      r.id = j.id;
      double d0 = nowMs();
      decodeThumb(j, r);
      int64_t us = (int64_t) ((nowMs() - d0) * 1000);
      decN++; decUs += us;
      int64_t m = decMaxUs.load();
      while (us > m && !decMaxUs.compare_exchange_weak(m, us)) {}
    }
    {
      std::lock_guard<std::mutex> lk(mu);
      if (full) done.push_front(std::move(r)); else done.push_back(std::move(r));
    }
    cvUp.notify_one();
    ALooper_wake(mainLooper);
  }
}

// ------------------------------------------------------------------ layout / scrolling
// Every layout value is a whole number of pixels. With fractional cells the per-cell rounding in the
// draw code flipped at different scroll positions for different rows, so the gaps between rows
// flickered by 1 px while scrolling. Whole numbers make all rows move in lockstep.
static void metrics() {
  if (curW <= 0) return;
  cols = curW > curH ? 5 : 3;   // 3 columns in portrait
  gap = std::max(1.f, roundf(dp));
  cellSz = floorf((curW - gap * (cols - 1)) / cols);
  pitch = cellSz + gap;
  gx0 = floorf((curW - (cols * cellSz + gap * (cols - 1))) * .5f);   // centre the few leftover pixels
  rowH = roundf(64 * dp);
}

// ---- edge physics: iOS-style rubber band while dragging past an edge, critically damped spring back (no wobble).
static float rubber(float x, float d) { return std::copysign((1.f - 1.f / (fabsf(x) * 0.55f / d + 1.f)) * d, x); }
static float unrubber(float y, float d) { float a = std::min(fabsf(y), d * 0.95f); return std::copysign(a / (0.55f * (1.f - a / d)), y); }
static float bandDrag(float pos, float delta, float lo, float hi, float d) {   // move pos by a finger delta, resisting outside lo..hi
  float raw = pos < lo ? lo + unrubber(pos - lo, d) : pos > hi ? hi + unrubber(pos - hi, d) : pos;
  raw += delta;
  return raw < lo ? lo + rubber(raw - lo, d) : raw > hi ? hi + rubber(raw - hi, d) : raw;
}
static const float kSpringW = 14.f;   // spring stiffness (1/s): higher snaps back faster
// Offset x and speed v of a critically damped spring, t seconds after starting at x0 with speed v0.
static void spring(float x0, float v0, float t, float& x, float& v) {
  float c = v0 + kSpringW * x0, e = expf(-kSpringW * t);
  x = (x0 + c * t) * e;
  v = (v0 - kSpringW * c * t) * e;
}
static bool bounce;              // list/grid is springing back from an edge
static float bX0, bV0, bEdge, carryVel;   // carryVel: speed of the fling this touch interrupted
static int64_t bT0;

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

static float scrollBy(float d) {
  float& s = (view == LIST) ? listScroll : gridScroll;
  float old = s;
  s = std::min(std::max(s + d, 0.f), maxScroll());
  if (d != 0) scrollDir = d > 0 ? 1 : -1;
  return s - old;
}

static int64_t viewId() { return imgs[folders[curFolder].items[viewPos]].id; }

// Size of the current photo when it fits the screen (zoom 1). False while no texture exists yet.
static bool fitSize(float& fw, float& fh) {
  if (view != VIEW || curFolder >= (int) folders.size() || curW <= 0 || curH <= 0) return false;
  const auto& items = folders[curFolder].items;
  if (viewPos < 0 || viewPos >= (int) items.size()) return false;
  int64_t id = imgs[items[viewPos]].id;
  int w = 0, h = 0;
  auto fi = fulls.find(id);
  if (fi != fulls.end()) { w = fi->second.w; h = fi->second.h; }
  else { auto it = tex.find(id); if (it != tex.end()) { w = it->second.w; h = it->second.h; } }
  if (w <= 0 || h <= 0) return false;
  float s = std::min((float) curW / w, (float) curH / h);
  fw = w * s;
  fh = h * s;
  return true;
}

// Keep the zoomed photo covering the screen: no panning past its edges; centred on an axis where it is smaller than the screen.
static void clampPan() {
  float fw, fh;
  if (!fitSize(fw, fh)) { zoom = 1; panX = panY = 0; return; }
  if (pinching || zaSettle || panFling || zGlide || (touching && moved)) {   // moving: may stretch past the bounds, springs back afterwards
    zoom = std::min(std::max(zoom, kMinZoomFree), kMaxZoomFree);
    return;
  }
  zoom = std::min(std::max(zoom, 1.f), kMaxZoom);
  float mx = std::max(0.f, (fw * zoom - curW) * .5f), my = std::max(0.f, (fh * zoom - curH) * .5f);
  panX = std::min(std::max(panX, -mx), mx);
  panY = std::min(std::max(panY, -my), my);
}

static void resetZoom() {
  zoom = 1; panX = panY = 0;
  panFling = zAnim = zaSettle = zGlide = false;
  lastTapT = 0;
  if (hiT.t) trashTex(hiT.t);
  hiT = FTex{0, 0, 0, 0};
  hiReqId = -1;
}

// Zoomed in: the screen-sized decode is too soft, so ask once for a big one (long side up to hiCap) of the current photo.
static void requestHi() {
  const auto& items = folders[curFolder].items;
  if (viewPos < 0 || viewPos >= (int) items.size()) return;
  const Img& m = imgs[items[viewPos]];
  if (hiReqId == m.id) return;
  hiReqId = m.id;
  {
    std::lock_guard<std::mutex> lk(mu);
    if (fullPending.count(m.id | kHi)) return;
    fullQ.push_front(FullReq{m.id | kHi, m.path, hiCap, hiCap});
  }
  cv.notify_all();
}

// Glide to zoom z1 keeping the photo point under screen point (fx, fy) where it is (double tap).
static void startZoomAnim(float fx, float fy, float z1) {
  float fw, fh;
  if (!fitSize(fw, fh)) return;
  float k = z1 / zoom, cx = curW * .5f, cy = curH * .5f;
  float mx = std::max(0.f, (fw * z1 - curW) * .5f), my = std::max(0.f, (fh * z1 - curH) * .5f);
  sZ0 = zoom; sPx0 = panX; sPy0 = panY; sZ1 = z1;
  sPx1 = std::min(std::max((fx - cx) - (fx - cx - panX) * k, -mx), mx);   // clamp the TARGET, not every frame: no kinked path
  sPy1 = std::min(std::max((fy - cy) - (fy - cy - panY) * k, -my), my);
  panFling = false; zaSettle = zAnim = true;
  zaT0 = -1;
  dirty = true;
}

// Fingers lifted after a pinch: glide from wherever the photo is (possibly past its bounds, or zoomed out past 1x)
// to the nearest legal zoom and pan, keeping the point that was under the fingers where it was.
static void startSettle() {
  float fw, fh;
  if (!fitSize(fw, fh)) return;
  float tz = std::min(std::max(zoom, 1.f), kMaxZoom);
  float cx = curW * .5f, cy = curH * .5f, k = tz / zoom;
  float tx = (pinchX - cx) - (pinchX - cx - panX) * k;
  float ty = (pinchY - cy) - (pinchY - cy - panY) * k;
  float mx = std::max(0.f, (fw * tz - curW) * .5f), my = std::max(0.f, (fh * tz - curH) * .5f);
  tx = std::min(std::max(tx, -mx), mx);
  ty = std::min(std::max(ty, -my), my);
  if (fabsf(tz - zoom) < 0.002f && fabsf(tx - panX) < 0.5f && fabsf(ty - panY) < 0.5f) return;   // already legal
  panFling = false;
  sZ0 = zoom; sPx0 = panX; sPy0 = panY; sZ1 = tz; sPx1 = tx; sPy1 = ty;
  zaSettle = true;
  zAnim = true;
  zaT0 = -1;
  dirty = true;
}

// Runs on the frame's vsync timestamp, not on the wall clock: the wall clock at the moment the callback happens to
// run jitters by a few ms, and every ms of jitter is an uneven step of the glide on screen.
static void stepZoomAnim(int64_t vsyncNs) {
  const double now = vsyncNs * 1e-9;
  if (zaT0 < 0) zaT0 = now;   // the glide starts on the first frame it is drawn in
  float t = std::max(0.f, (float) (now - zaT0)), w = 20.f;
  bool end = t >= 0.45f;
  float e = end ? 1.f : 1.f - (1.f + w * t) * expf(-w * t);   // critically damped: soft start, soft landing
  zoom = end ? sZ1 : sZ0 * powf(sZ1 / sZ0, e);
  // pan follows the zoom (not the clock), so the point being zoomed on stays put on screen
  float f = fabsf(sZ1 - sZ0) > 0.001f ? (zoom - sZ0) / (sZ1 - sZ0) : e;
  panX = sPx0 + (sPx1 - sPx0) * f;
  panY = sPy0 + (sPy1 - sPy0) * f;
  if (end) { zaSettle = zAnim = false; clampPan(); }
  dirty = true;
}

// Ask for the current photo and its neighbours at screen size (current first, then the swipe direction).
static void requestFull() {
  resetZoom();   // every newly shown photo starts fitted to the screen
  const auto& items = folders[curFolder].items;
  const int n = (int) items.size();
  static const int order[5] = {0, 1, -1, 2, -2};
  std::deque<FullReq> q;
  int64_t cur = viewId();
  bool curReady = fulls.count(cur) > 0;
  {
    std::lock_guard<std::mutex> lk(mu);
    for (int k = 0; k < 5; k++) {
      int pos = viewPos + order[k] * viewDir;
      if (pos < 0 || pos >= n) continue;
      const Img& m = imgs[items[pos]];
      fullPos[m.id] = pos;
      if (fulls.count(m.id) || fullPending.count(m.id)) continue;
      q.push_back(FullReq{m.id, m.path, curW, curH});
    }
    fullQ = std::move(q);
  }
  if (curReady) logf("viewer: current already decoded (instant)");
  else fullReqT = nowMs();
  cv.notify_all();
  dirty = true;
}

static void clearFulls() {
  resetZoom();
  for (auto& kv : fulls) trashTex(kv.second.t);
  fulls.clear();
  fullPos.clear();
  std::lock_guard<std::mutex> lk(mu);
  fullQ.clear();
}

static bool goBack() {
  bounce = false;
  if (view == VIEW) { view = GRID; clearFulls(); dirty = true; return true; }
  if (view == GRID) { view = LIST; needScan = true; dirty = true; return true; }
  return false;
}

// ------------------------------------------------------------------ input
static float tx0, ty0, tlx, tly;
static bool gestureZoom;   // gestureZoom: this touch sequence involved a pinch, so its lift-off is neither a tap nor a photo swipe
static double pinchEndT;
static float pinchDist, pinchRaw, panStartX;   // pinchRaw: zoom before the soft limits
static float softZoom(float r) { return r > kMaxZoom ? kMaxZoom * powf(r / kMaxZoom, 0.35f) : r < 1.f ? powf(r, 0.35f) : r; }
static float rawZoom(float z) { return z > kMaxZoom ? kMaxZoom * powf(z / kMaxZoom, 1.f / 0.35f) : z < 1.f ? powf(z, 1.f / 0.35f) : z; }
// Velocity tracking the way Android does it (VelocityTracker, default LSQ2 strategy): fit a parabola
// y(t) = c0 + c1*t + c2*t^2 to the touch samples of the last 100 ms (t = 0 at the newest sample) and take
// c1, the slope at the newest sample, as the finger speed. A plain average over 100 ms reads too low for a
// flick that is still speeding up when the finger lifts, which made every fling too weak.
static const int NS = 24;
static float sX[NS], sY[NS];
static double sT[NS];
static int sC;
static void pushS(float x, float y, double t) {
  if (sC > 0 && t - sT[(sC - 1) % NS] > 0.04) sC = 0;   // finger was still for 40 ms: forget the old samples (as Android does)
  sX[sC % NS] = x; sY[sC % NS] = y; sT[sC % NS] = t; sC++;
}
static float calcVel(const float* sv) {   // sv = sX or sY: the same fit, once per axis
  if (sC < 2) return 0;
  const int newest = (sC - 1) % NS;
  double tt[NS], yy[NS];
  int m = 0;
  for (int k = 0; k < std::min(sC, NS); k++) {
    int j = (sC - 1 - k) % NS;
    double age = sT[newest] - sT[j];
    if (age > 0.1) break;
    tt[m] = -age; yy[m] = sv[j]; m++;
  }
  if (m < 2) return 0;
  const int n = std::min(3, m);   // unknowns: 3 for a parabola, 2 (a line) when there are only 2 samples
  double A[3][4] = {};            // normal equations of the least-squares fit, augmented column last
  for (int i = 0; i < m; i++) {
    double pw[5] = {1, tt[i], tt[i] * tt[i], tt[i] * tt[i] * tt[i], tt[i] * tt[i] * tt[i] * tt[i]};
    for (int r = 0; r < n; r++) {
      for (int c = 0; c < n; c++) A[r][c] += pw[r + c];
      A[r][n] += pw[r] * yy[i];
    }
  }
  for (int c = 0; c < n; c++) {   // Gaussian elimination with partial pivoting
    int piv = c;
    for (int r = c + 1; r < n; r++) if (fabs(A[r][c]) > fabs(A[piv][c])) piv = r;
    if (fabs(A[piv][c]) < 1e-12) return 0;
    for (int k = 0; k <= n; k++) std::swap(A[c][k], A[piv][k]);
    for (int r = c + 1; r < n; r++) {
      double f = A[r][c] / A[c][c];
      for (int k = c; k <= n; k++) A[r][k] -= f * A[c][k];
    }
  }
  double x[3] = {0, 0, 0};
  for (int r = n - 1; r >= 0; r--) {
    double v = A[r][n];
    for (int c = r + 1; c < n; c++) v -= A[r][c] * x[c];
    x[r] = v / A[r][r];
  }
  return -(float) x[1];   // scroll runs opposite to the finger; px per second
}

// Fling physics of Android's OverScroller (what RecyclerView and Compose lists use). The distance grows
// much faster than linearly with the release speed, so a hard flick travels far and a gentle one stops soon.
// total distance = friction*coeff * exp(k/(k-1) * ln(0.35*v / (friction*coeff))), k = ln(0.78)/ln(0.9);
// position over time: dist * (1 - (1 - t/T)^k); velocity: v * (1 - t/T)^(k-1).
static const float kDecel = logf(0.78f) / logf(0.9f);   // 2.358
static float flingS0, flingV0, flingDur, flingDist;
static int64_t flingT0;
static void startBounce(float v, int64_t ns) {
  float s = (view == LIST) ? listScroll : gridScroll;
  bEdge = std::min(std::max(s, 0.f), maxScroll());
  bX0 = s - bEdge; bV0 = std::min(std::max(v, -4000.f * dp), 4000.f * dp); bT0 = ns;
  bounce = true; fling = false; vel = 0;
}
static void startFling(float v, int64_t upNs) {
  if (v * carryVel > 0) v = std::copysign(std::min(std::hypot(v, carryVel), 16000.f * dp), v);   // add energy, not speed
  const float coeff = 0.015f * 9.80665f * 39.37f * 160.f * dp * 0.84f;   // 0.015 = ViewConfiguration friction, scaled to the screen density
  const float ref = coeff / 0.35f;
  flingDur = kDecel * 0.35f * powf(fabsf(v) / ref, 1.f / (kDecel - 1.f));
  flingDist = v * flingDur / kDecel;
  flingV0 = v;
  flingS0 = (view == LIST) ? listScroll : gridScroll;
  flingT0 = upNs;
  fling = true;
}

// Pan momentum in the viewer: the same OverScroller-style fling as the lists, in two dimensions. (vx, vy) is the
// finger velocity in px/s; the photo keeps travelling in that direction and slows down like a glass surface under
// friction. It stops at the photo's edges (see frame()).
struct Axis { bool spring; float t0, x0, v0, edge; };
static Axis pax, pay;
static void startPanFling(float vx, float vy, int64_t upNs) {
  float fw, fh;
  if (!fitSize(fw, fh)) return;
  float mx = std::max(0.f, (fw * zoom - curW) * .5f), my = std::max(0.f, (fh * zoom - curH) * .5f);
  bool out = fabsf(panX) > mx + .5f || fabsf(panY) > my + .5f;
  float v = std::hypot(vx, vy);
  if (v < 50 * dp) { if (!out) return; vx = vy = v = 0; }
  if (v > 8000 * dp) { vx *= 8000 * dp / v; vy *= 8000 * dp / v; v = 8000 * dp; }
  const float coeff = 0.015f * 9.80665f * 39.37f * 160.f * dp * 0.84f;   // same constants as startFling
  const float ref = coeff / 0.35f;
  pfDur = v > 0 ? kDecel * 0.35f * powf(v / ref, 1.f / (kDecel - 1.f)) : 0;
  float dist = v * pfDur / kDecel;
  pfDX = v > 0 ? vx / v * dist : 0;
  pfDY = v > 0 ? vy / v * dist : 0;
  pfX0 = panX; pfY0 = panY;
  auto init = [](float p, float m, float vel) {   // already past the edge at lift-off: spring straight away
    float edge = std::min(std::max(p, -m), m);
    return Axis{fabsf(p - edge) > .5f, 0, p - edge, vel, edge};
  };
  pax = init(panX, mx, vx); pay = init(panY, my, vy);
  pfT0 = upNs;
  panFling = true;
}

// One frame of one pan axis. Returns true when it has come to rest.
static bool stepAxis(Axis& a, float& pan, float p0, float travel, float m, float t) {
  float f = 1.f, speed = 0;
  if (t < pfDur) {
    f = 1.f - powf(1.f - t / pfDur, kDecel);
    speed = travel * kDecel / pfDur * powf(1.f - t / pfDur, kDecel - 1.f);
  }
  if (!a.spring) {
    pan = p0 + travel * f;
    if (fabsf(pan) <= m) return t >= pfDur;
    a.edge = std::copysign(m, pan);   // hit the edge: hand the remaining speed to the spring
    a.spring = true; a.t0 = t; a.x0 = 0;
    a.v0 = std::min(std::max(speed, -4000.f * dp), 4000.f * dp);
    pan = a.edge;
  }
  float x, v;
  spring(a.x0, a.v0, t - a.t0, x, v);
  pan = a.edge + x;
  return fabsf(x) < .5f && fabsf(v) < 20.f * dp;
}

// ---- momentum after a pinch: the photo keeps zooming and drifting with the speed the fingers had when they lifted, then
// slows down. Incremental (per frame, on the vsync clock) because zoom and drift act together around a focal point that
// itself moves. An edge takes away the speed into it and the photo eases back; zoom stops at 1x and at kMaxZoom.
static float gvx, gvy, gvz, gfx, gfy;   // speeds (px/s, px/s, d(ln zoom)/dt per s) and the focal point (screen px)
static int64_t gLastNs;
static bool startPinchGlide() {
  float fw, fh;
  if (!fitSize(fw, fh) || zoom < 1.f || zoom > kMaxZoom) return false;   // out of range: the settle glide handles it
  float vx = pgx, vy = pgy, vz = std::min(std::max(pgz, -4.f), 4.f);
  float v = std::hypot(vx, vy);
  if (v < 40 * dp && fabsf(vz) < 0.12f) return false;   // fingers were (almost) still
  if (v > 6000 * dp) { vx *= 6000 * dp / v; vy *= 6000 * dp / v; }
  gvx = vx; gvy = vy; gvz = vz;
  gfx = pinchX; gfy = pinchY;
  gLastNs = 0;
  panFling = zAnim = zaSettle = false;
  zGlide = true;
  dirty = true;
  logf("pinch glide: drift %.0f px/s, zoom %.2f /s", v, vz);
  return true;
}

static void stepGlide(int64_t ns, float fw, float fh) {
  const double dt0 = gLastNs ? (ns - gLastNs) * 1e-9 : 0;
  gLastNs = ns;
  if (dt0 <= 0) return;   // the first frame only records the time
  const float dt = (float) std::min(dt0, 0.05);
  const float z0 = zoom, want = z0 * expf(gvz * dt), z1 = std::min(std::max(want, 1.f), kMaxZoom);
  if (z1 != want) gvz = 0;   // reached a zoom limit
  const float k = z1 / z0, cx = curW * .5f, cy = curH * .5f;
  const float nfx = gfx + gvx * dt, nfy = gfy + gvy * dt;
  panX = (nfx - cx) - (gfx - cx - panX) * k;
  panY = (nfy - cy) - (gfy - cy - panY) * k;
  gfx = nfx; gfy = nfy; zoom = z1;
  const float mx = std::max(0.f, (fw * zoom - curW) * .5f), my = std::max(0.f, (fh * zoom - curH) * .5f);
  const float pull = expf(-kSpringW * dt);
  bool out = false;
  auto edge = [&](float& p, float m, float& v) {   // past an edge: the speed into it is lost and the photo eases back in
    const float lim = std::min(std::max(p, -m), m);
    if (p == lim) return;
    if ((p > lim && v > 0) || (p < lim && v < 0)) v = 0;
    p = lim + (p - lim) * pull;
    if (fabsf(p - lim) > .5f) out = true;
  };
  edge(panX, mx, gvx);
  edge(panY, my, gvy);
  gvx *= expf(-4.f * dt); gvy *= expf(-4.f * dt); gvz *= expf(-6.f * dt);
  if (!out && std::hypot(gvx, gvy) < 20 * dp && fabsf(gvz) < 0.04f) { zGlide = false; clampPan(); }
  dirty = true;
}

static void copyLog();

static void tap(float x, float y) {
  if (kStats && statsT.t && x < statsT.w && y < statsT.h) { copyLog(); return; }
  if (view == LIST) {
    int r = (int) floorf((y + roundf(listScroll)) / rowH);
    if (r >= 0 && r < (int) folders.size()) { curFolder = r; view = GRID; gridScroll = 0; }
  } else if (view == GRID && curFolder < (int) folders.size()) {
    int c = (int) floorf((x - gx0) / pitch), r = (int) floorf((y + roundf(gridScroll)) / pitch);
    int i = r * cols + c;
    if (c >= 0 && c < cols && r >= 0 && i < (int) folders[curFolder].items.size()) {
      viewPos = i;
      view = VIEW;
      viewDir = 1;
      requestFull();
    }
  } else if (view == VIEW) {   // double tap: zoom in around the tap, or back out when already zoomed
    double now = nowMs();
    if (lastTapT > 0 && now - lastTapT < 300 && std::hypot(x - lastTapX, y - lastTapY) < 48 * dp) {
      lastTapT = 0;
      startZoomAnim(x, y, zoom > 1.001f ? 1.f : kDoubleTapZoom);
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

// Two-finger gesture in the viewer. Uses the first two pointers still down (skip = index of a pointer that was
// just lifted, or -1). Returns false when fewer than two remain.
static bool startPinch(AInputEvent* e, int skip) {
  int n = (int) AMotionEvent_getPointerCount(e), a = -1, b = -1;
  for (int i = 0; i < n && b < 0; i++) {
    if (i == skip) continue;
    if (a < 0) a = i; else b = i;
  }
  sC = 0;   // old finger samples belong to a different gesture
  panFling = zAnim = zaSettle = zGlide = false;
  if (b < 0) { pinching = false; return false; }   // (the pinch speed in pgx.. is kept: a glide may use it)
  pgx = pgy = pgz = 0; pgT = -1;
  float x0 = AMotionEvent_getX(e, a), y0 = AMotionEvent_getY(e, a), x1 = AMotionEvent_getX(e, b), y1 = AMotionEvent_getY(e, b);
  pinchX = (x0 + x1) * .5f;
  pinchY = (y0 + y1) * .5f;
  pinchDist = std::hypot(x1 - x0, y1 - y0);
  pinching = true;
  pinchRaw = rawZoom(zoom);
  gestureZoom = true;
  moved = true;
  return true;
}

// Zoom by the change in finger distance, keeping the image point under the fingers' midpoint under the midpoint
// (which also pans when the midpoint moves).
static void pinchMoveXY(float x0, float y0, float x1, float y1) {
  float mx = (x0 + x1) * .5f, my = (y0 + y1) * .5f, dist = std::hypot(x1 - x0, y1 - y0);
  float z0 = zoom;
  if (pinchDist > 1.f && dist > 1.f) {   // 1:1 with the fingers inside 1..kMaxZoom, increasing resistance outside
    // pinchRaw may only travel inside the range that softZoom maps onto [kMinZoomFree, kMaxZoomFree]. Letting it run
    // further (it used to go 0.2..40) left a dead zone: the zoom sat pinned at the limit while the fingers had to
    // come back a long way before it reacted. It also made clampPan() cut the zoom AFTER the pan had been computed for
    // the uncut one, so the photo jumped under the fingers at the limits.
    pinchRaw = std::min(std::max(pinchRaw * dist / pinchDist, rawZoom(kMinZoomFree)), rawZoom(kMaxZoomFree));
    zoom = std::min(std::max(softZoom(pinchRaw), kMinZoomFree), kMaxZoomFree);
  }
  float k = zoom / z0, cx = curW * .5f, cy = curH * .5f;
  panX = (mx - cx) - (pinchX - cx - panX) * k;
  panY = (my - cy) - (pinchY - cy - panY) * k;
  if (pgT >= 0) {   // speed of the midpoint and of the zoom, smoothed over a few frames: what the photo keeps when the fingers lift
    const double dt = curSt - pgT;
    if (dt > 0.003 && dt < 0.06) {
      const float a = 0.4f, ivx = (float) ((mx - pinchX) / dt), ivy = (float) ((my - pinchY) / dt), ivz = (float) (logf(zoom / z0) / dt);
      pgx += (ivx - pgx) * a; pgy += (ivy - pgy) * a; pgz += (ivz - pgz) * a;
      pgT = curSt;
    } else if (dt >= 0.06) { pgx = pgy = pgz = 0; pgT = curSt; }
  } else pgT = curSt;
  pinchX = mx; pinchY = my; pinchDist = dist;
  clampPan();
}

// ---- touch resampling: what Android's own view system does (InputConsumer) and NativeActivity does not.
// The touch panel reports at its own rate (60/120/240 Hz) while the screen draws at 90 Hz. Moving the photo or list
// by the newest finger position at each frame makes the step per frame uneven (one sample, two, none...), and at slow
// speed that reads as stick-slip, like friction. So the events are only recorded here, and once per frame the finger
// position at (frame time - 5 ms) is computed: interpolated between the two samples around that time, or, when none
// is newer, extrapolated by at most min(gap / 2, 8 ms) from the last two. Same constants as Android.
struct TS { double t; float x0, y0, x1, y1; };   // one touch sample: time (s) and the first two pointers
static const int kTS = 32;
static TS tsBuf[kTS];
static int tsN;
static void tsAdd(double t, float x0, float y0, float x1, float y1) {
  if (tsN > 0 && t <= tsBuf[tsN - 1].t) { tsBuf[tsN - 1] = TS{t, x0, y0, x1, y1}; return; }   // same instant: keep the newer
  if (tsN == kTS) { memmove(tsBuf, tsBuf + 1, (kTS - 1) * sizeof(TS)); tsN--; }
  tsBuf[tsN++] = TS{t, x0, y0, x1, y1};
}

// What a finger position does: scroll the list or grid, pan a zoomed photo, or (two fingers) pinch.
static void touchStep(float x, float y, float x1, float y1) {
  if (pinching) { pinchMoveXY(x, y, x1, y1); return; }
  if (!moved && std::hypot(x - tx0, y - ty0) > (view == VIEW && zoom > 1.001f ? 3 : 8) * dp) {
    moved = true;
    if (view == VIEW) { tlx = x; tly = y; }   // zoomed pan starts from here, like Android's own scrolling: no 8 dp jump in one frame
    else { tlx = x; tly = y; }                // lists too: no 8 dp jolt on the first frame
  }
  if (moved && view != VIEW && !ignoreTouch && y != tly) {
    float& sc = (view == LIST) ? listScroll : gridScroll;
    scrollDir = y < tly ? 1 : -1;
    sc = bandDrag(sc, tly - y, 0, maxScroll(), (float) curH);
  }
  if (moved && view == VIEW && zoom > 1.001f && !ignoreTouch && !zaSettle) {   // zoomed in: one finger pans the photo (not while it glides back after a pinch)
    float fw, fh;
    if (fitSize(fw, fh)) {
      float mx = std::max(0.f, (fw * zoom - curW) * .5f), my = std::max(0.f, (fh * zoom - curH) * .5f);
      panX = mx > 0 ? bandDrag(panX, x - tlx, -mx, mx, (float) curW) : 0;
      panY = my > 0 ? bandDrag(panY, y - tly, -my, my, (float) curH) : 0;
    }
  }
  tlx = x;
  tly = y;
}

// Before the set of fingers changes or they lift: apply the newest real position as it is, so nothing is lost.
static void flushTouch() {
  if (tsN == 0) return;
  if (view == VIEW && pinching) { tsN = 0; return; }   // the pinch is drawn a few ms behind the fingers: jumping to their last position now would be a visible snap at release
  const TS l = tsBuf[tsN - 1];
  tsN = 0;
  touchStep(l.x0, l.y0, l.x1, l.y1);
}

// Start a fresh sample series from the fingers still down (skip = pointer index that just lifted, or -1).
static void tsSeed(AInputEvent* e, int skip, double t) {
  tsN = 0;
  int n = (int) AMotionEvent_getPointerCount(e), a = -1, b = -1;
  for (int i = 0; i < n && b < 0; i++) {
    if (i == skip) continue;
    if (a < 0) a = i; else b = i;
  }
  if (a < 0) return;
  float x0 = AMotionEvent_getX(e, a), y0 = AMotionEvent_getY(e, a);
  tsAdd(t, x0, y0, b >= 0 ? AMotionEvent_getX(e, b) : x0, b >= 0 ? AMotionEvent_getY(e, b) : y0);
}

// Once per frame, from frame(): move things to the finger position resampled to this frame.
// Viewer: the newest finger sample is usually ~15 ms old when a frame starts (measured: 90% of pinch frames had nothing
// newer than vsync - 5 ms). Asking for "vsync - 5 ms" then just returns the newest sample, and because the panel reports
// faster than the screen draws, a frame gets one new sample or two: uneven steps, i.e. jiggle. So in the viewer the
// photo is placed at a fixed delay behind the stream, equal to the peak age of the newest sample, and always interpolated
// between two real samples: even steps, at no more latency than the photo had before.
static double rsLag = 0.012;   // viewer resample delay (s), follows the peak age of the newest sample
static void applyTouch(int64_t vsyncNs) {
  if (!touching || tsN == 0) return;
  const TS& last = tsBuf[tsN - 1];
  double st = vsyncNs * 1e-9 - 0.005;   // RESAMPLE_LATENCY
  if (view == VIEW) {
    const double age = vsyncNs * 1e-9 - last.t;
    if (age > 0 && age < 0.030) rsLag = std::max(age, rsLag - 0.0005);   // peak hold, decays 0.5 ms per frame
    rsLag = std::min(std::max(rsLag, 0.006), 0.030);
    st = vsyncNs * 1e-9 - rsLag - 0.001;
  }
  float x0 = last.x0, y0 = last.y0, x1 = last.x1, y1 = last.y1;
  if (tsN == 1 || st <= tsBuf[0].t) {
    x0 = tsBuf[0].x0; y0 = tsBuf[0].y0; x1 = tsBuf[0].x1; y1 = tsBuf[0].y1;
  } else if (st < last.t) {   // between two real samples: interpolate
    int i = tsN - 2;
    while (i > 0 && tsBuf[i].t > st) i--;
    const TS& a = tsBuf[i];
    const TS& b = tsBuf[i + 1];
    float f = (float) ((st - a.t) / (b.t - a.t));
    x0 = a.x0 + f * (b.x0 - a.x0); y0 = a.y0 + f * (b.y0 - a.y0);
    x1 = a.x1 + f * (b.x1 - a.x1); y1 = a.y1 + f * (b.y1 - a.y1);
  } else if (view != VIEW) {   // lists only: in the viewer a wrong guess shows as a step back (jiggle)
                              // nothing newer than the sample time: extrapolate a little from the last two
    const TS& p = tsBuf[tsN - 2];
    double d = last.t - p.t;
    if (d >= 0.002 && d <= 0.020) {
      double t2 = std::min(st, last.t + std::min(d * 0.5, 0.008));
      float f = (float) ((t2 - last.t) / d);
      x0 = last.x0 + f * (last.x0 - p.x0); y0 = last.y0 + f * (last.y0 - p.y0);
      x1 = last.x1 + f * (last.x1 - p.x1); y1 = last.y1 + f * (last.y1 - p.y1);
    }
  }
  if (pinching) { pinchFr++; if (tsN > 1 && st >= last.t) pinchHeld++; }   // held: the newest finger sample is older than this frame
  curSt = st;
  touchStep(x0, y0, x1, y1);
}

static int32_t onInput(android_app*, AInputEvent* e) {
  int type = AInputEvent_getType(e);
  if (type == AINPUT_EVENT_TYPE_MOTION) {
    int action = AMotionEvent_getAction(e) & AMOTION_EVENT_ACTION_MASK;
    float x = AMotionEvent_getX(e, 0), y = AMotionEvent_getY(e, 0);
    double t = AMotionEvent_getEventTime(e) / 1e9;
    if (action == AMOTION_EVENT_ACTION_DOWN) {
      tx0 = x; ty0 = y; tlx = x; tly = y; vel = 0; moved = false; touching = true;
      pinching = false; gestureZoom = false;
      panFling = false; zAnim = false; zaSettle = false; zGlide = false;   // a touch catches a gliding photo
      carryVel = fling ? vel : 0; panStartX = panX;
      caught = fling || (bounce && fabsf((view == LIST ? listScroll : gridScroll) - bEdge) > 8 * dp);
      bounce = false;   // touching a moving list stops it, and that touch must not open a photo
      fling = false; lastVs = 0; sC = 0; pushS(x, y, t);
      tsN = 0; tsAdd(t, x, y, x, y);
      float ed = 24 * dp;   // system gesture zones (back / home)
      sideTouch = x < ed || x > curW - ed;   // side edge: no taps or photo swipes, but vertical scrolling still works
      ignoreTouch = y > curH - 32 * dp;      // bottom edge (home gesture): ignore completely
    } else if (action == AMOTION_EVENT_ACTION_MOVE) {
      // Only record here: the list or photo moves once per frame, from the resampled position (applyTouch).
      evMs = AMotionEvent_getEventTime(e) / 1e6;
      int pc = (int) AMotionEvent_getPointerCount(e);
      for (size_t h = 0, hn = AMotionEvent_getHistorySize(e); h < hn; h++) {   // every sample since the last event
        double ht = AMotionEvent_getHistoricalEventTime(e, h) / 1e9;
        float hx = AMotionEvent_getHistoricalX(e, 0, h), hy = AMotionEvent_getHistoricalY(e, 0, h);
        tsAdd(ht, hx, hy, pc >= 2 ? AMotionEvent_getHistoricalX(e, 1, h) : hx, pc >= 2 ? AMotionEvent_getHistoricalY(e, 1, h) : hy);
        if (!pinching) pushS(hx, hy, ht);   // raw samples: the fling velocity wants the real timing
      }
      tsAdd(t, x, y, pc >= 2 ? AMotionEvent_getX(e, 1) : x, pc >= 2 ? AMotionEvent_getY(e, 1) : y);
      if (!pinching) pushS(x, y, t);
    } else if (action == AMOTION_EVENT_ACTION_POINTER_DOWN) {
      flushTouch();   // apply the newest position of the old set of fingers first
      if (view == VIEW && !ignoreTouch) startPinch(e, -1);
      tsSeed(e, -1, t);
    } else if (action == AMOTION_EVENT_ACTION_POINTER_UP) {
      flushTouch();
      int up = (int) ((AMotionEvent_getAction(e) & AMOTION_EVENT_ACTION_POINTER_INDEX_MASK) >> AMOTION_EVENT_ACTION_POINTER_INDEX_SHIFT);
      if (pinching) {
        if (!startPinch(e, up)) {   // one finger left: it carries on as a pan, from where it is now (no jump)
          int r = up == 0 ? 1 : 0;
          tlx = AMotionEvent_getX(e, r);
          tly = AMotionEvent_getY(e, r);
          panStartX = panX;
          pinchEndT = t;
          if (zoom < 1.f || zoom > kMaxZoom) startSettle();   // otherwise keep panning; edges spring back on lift
        }
      }
      tsSeed(e, up, t);
    } else if (action == AMOTION_EVENT_ACTION_CANCEL) {
      tsN = 0;
      if (pinching) { pinching = false; startSettle(); }
      touching = false;   // the system took the gesture (back/home swipe): do nothing
    } else if (action == AMOTION_EVENT_ACTION_UP) {
      flushTouch();   // the last real finger position counts, not a resampled one
      touching = false;
      if (pinching) { pinching = false; startSettle(); }
      if (ignoreTouch) {}
      else if (!moved) { if (!sideTouch && !caught) tap(x, y); }
      else if (view == VIEW) {
        if (zoom > 1.001f) {   // zoomed: no photo change (zoom out first); the lift-off flicks the photo along
          pushS(x, y, t);
          if (!zaSettle && !(t - pinchEndT < 0.15 && startPinchGlide())) startPanFling(t - pinchEndT < 0.15 ? 0 : -calcVel(sX), t - pinchEndT < 0.15 ? 0 : -calcVel(sY), AMotionEvent_getEventTime(e));   // calcVel is scroll direction, a pan follows the finger
          float fw, fh, dx = x - tx0;
          if (!gestureZoom && !sideTouch && fitSize(fw, fh) && fabsf(dx) > curW * 0.25f && fabsf(dx) > 2 * fabsf(y - ty0)) {
            float mx = std::max(0.f, (fw * zoom - curW) * .5f);
            if (dx > 0 ? panStartX >= mx - 2 : panStartX <= 2 - mx) swipe(x, y);   // already at that edge: next photo
          }
        } else if (!sideTouch && !gestureZoom) {
          swipe(x, y);
        }
      }
      else {
        pushS(x, y, t);   // the lift-off sample counts too: if the finger rested for 40 ms before lifting there is no fling
        if (t - AMotionEvent_getDownTime(e) / 1e9 > 0.3) carryVel = 0;   // held too long: no build-up
        vel = std::min(std::max(calcVel(sY), -8000.f * dp), 8000.f * dp);
        if (fabsf(vel) >= 50 * dp) startFling(vel, AMotionEvent_getEventTime(e));
        else vel = 0;
      }
    }
    if (action == AMOTION_EVENT_ACTION_UP || action == AMOTION_EVENT_ACTION_CANCEL) {   // never rest out of bounds
      if (view == VIEW) { if (!zAnim && !panFling && !zGlide) startSettle(); }
      else {
        float sc = (view == LIST) ? listScroll : gridScroll;
        if (sc < 0 || sc > maxScroll()) startBounce(fling ? vel : 0, AMotionEvent_getEventTime(e));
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
  if (cmd == APP_CMD_INIT_WINDOW && a->window) {
    initWindow(a->window);
  } else if (cmd == APP_CMD_TERM_WINDOW) {
    termWindow();
  } else if (cmd == APP_CMD_RESUME) {
    if (!permitted && !requested) { requested = true; requestPerm(); }
    if (permitted && view == LIST) needScan = true;
  }
  dirty = true;
}

// ------------------------------------------------------------------ per-frame work
static void wantImg(int i) { wantIdx.push_back(i); }

static void publishWanted() {
  std::deque<Job> q;
  {
    std::lock_guard<std::mutex> lk(mu);
    for (int i : wantIdx) {
      const Img& m = imgs[i];
      if (tex.count(m.id) || failed.count(m.id) || pending.count(m.id)) continue;
      q.push_back(Job{m.id, m.path, m.mt});
    }
    wanted = std::move(q);
    if (!wanted.empty()) cv.notify_all();
  }
  wantIdx.clear();
}

// adopt textures finished by the upload thread (no GL work on the main thread)
static bool drain() {
  std::vector<Rdy> rd;
  bool more = false;
  {
    std::lock_guard<std::mutex> lk(mu);
    rd.swap(ready);
  }
  if (upState == 2) {   // fallback: shared context unavailable, upload inline
    std::vector<Res> b;
    {
      std::lock_guard<std::mutex> lk(mu);
      while (!done.empty() && b.size() < 4) { b.push_back(std::move(done.front())); done.pop_front(); }
      more = !done.empty();
    }
    if (!b.empty()) cv.notify_all();
    for (Res& r : b) processUp(r, rd);
  }
  if (!rd.empty()) {
    std::lock_guard<std::mutex> lk(mu);
    for (Rdy& o : rd) { if (o.full) fullPending.erase(o.id); else pending.erase(o.id); }
  }
  bool changed = false;
  for (Rdy& o : rd) {
    if (o.full && (o.id & kHi)) {   // hi-res decode for zooming: keep only if it is still the photo on screen
      int64_t rid = o.id & ~kHi;
      if (o.t && view == VIEW && curFolder < (int) folders.size() && rid == viewId()) {
        if (hiT.t) trashTex(hiT.t);
        hiT = FTex{o.t, o.w, o.h, 0};
        logf("viewer: hi-res %dx%d ready", o.w, o.h);
        changed = true;
      } else {
        trashTex(o.t);
      }
      continue;
    }
    if (o.full) {
      auto pi = fullPos.find(o.id);
      if (o.t && view == VIEW && curFolder < (int) folders.size() && pi != fullPos.end()) {
        auto old = fulls.find(o.id);
        if (old != fulls.end()) trashTex(old->second.t);
        fulls[o.id] = FTex{o.t, o.w, o.h, pi->second};
        if (o.id == viewId()) logf("viewer: sharp after %.0f ms", nowMs() - fullReqT);
        while (fulls.size() > 5) {   // keep the 5 closest to the current photo
          auto far = fulls.begin();
          for (auto it = fulls.begin(); it != fulls.end(); ++it)
            if (abs(it->second.pos - viewPos) > abs(far->second.pos - viewPos)) far = it;
          trashTex(far->second.t);
          fulls.erase(far);
        }
        changed = true;
      } else {
        trashTex(o.t);
      }
      continue;
    }
    if (!o.t) { failed.insert(o.id); continue; }
    auto it = tex.find(o.id);
    if (it != tex.end()) trashTex(it->second.t);
    Tex& t = tex[o.id];
    t.t = o.t; t.w = o.w; t.h = o.h; t.use = frameNo;
    if (!firstThumb) firstThumb = nowMs() - tStart;
    changed = true;
  }
  if (changed && tex.size() > kMaxTex) {   // evict least-recently-drawn
    std::vector<std::pair<uint32_t, int64_t>> v;
    for (auto& kv : tex) if (kv.second.use != frameNo) v.push_back({kv.second.use, kv.first});
    std::sort(v.begin(), v.end());
    size_t del = std::min(v.size(), tex.size() - kMaxTex + 32);
    for (size_t i = 0; i < del; i++) {
      trashTex(tex[v[i].second].t);
      tex.erase(v[i].second);
    }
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
  logf("scan timing: MediaStore query %.0f ms, %.0f ms from start until applied (%zu rows)", queryMs, nowMs() - scanStartMs, r.imgs.size());
  lastGen = pendingGen;   // the library we hold now matches this generation
  bool same = r.imgs.size() == imgs.size();   // identical result: keep everything as it is (no list rebuild, no cache re-warm from zero)
  for (size_t i = 0; same && i < imgs.size(); i++)
    same = r.imgs[i].id == imgs[i].id && r.imgs[i].mt == imgs[i].mt && r.imgs[i].path == imgs[i].path;
  if (same) {
    logf("scan done: unchanged (%zu images)", imgs.size());
    scanned = true;
    return;
  }
  imgs = std::move(r.imgs);
  folders = std::move(r.folders);
  logf("scan done: %zu images, %zu folders", imgs.size(), folders.size());
  {
    std::lock_guard<std::mutex> lk(mu);
    warmList.clear();
    warmList.reserve(imgs.size());
    for (const Img& m : imgs) warmList.push_back(Job{m.id, m.path, m.mt});
    warmPos = 0;
  }
  cv.notify_all();
  if (names.size() > 400) clearNames();   // names are keyed by text, so a rescan keeps them
  scanned = true;
  dirty = true;
}

static void drawCell(int idx, float x, float y, float s) {
  auto it = tex.find(imgs[idx].id);
  if (it == tex.end()) { drawTex(grayTex, x, y, s, s); return; }
  Tex& t = it->second;
  t.use = frameNo;
  float u0 = 0, v0 = 0, u1 = 1, v1 = 1;   // center-crop to a square
  if (t.w > t.h) { float k = (1.f - (float) t.h / t.w) * .5f; u0 = k; u1 = 1.f - k; }
  else if (t.h > t.w) { float k = (1.f - (float) t.w / t.h) * .5f; v0 = k; v1 = 1.f - k; }
  glBindTexture(GL_TEXTURE_2D, t.t);
  quad(x, y, s, s, u0, v0, u1, v1);
}

static void drawList() {
  int n = (int) folders.size();
  if (!n) return;
  const float so = roundf(listScroll);
  int r0 = std::max(0, (int) floorf(so / rowH));
  int r1 = std::min(n - 1, (int) floorf((so + curH) / rowH));
  // A folder name is rendered to a texture through JNI (Paint, Bitmap, Canvas). Doing that for several
  // new rows inside one frame is a visible hitch, so only a few are built per frame: visible rows first,
  // then the rows about to scroll in. A row whose name is not ready yet just shows its divider.
  int budget = (touching || fling) ? 1 : 6;
  int upBudget = (touching || fling) ? 4 : 12;   // uploads of names the scan thread already rendered (cheap)
  bool missing = false;
  auto ensure = [&](int r) -> const TextTex* {
    if (r < 0 || r >= n) return nullptr;
    auto it = names.find(folders[r].name);
    if (it != names.end()) return &it->second;
    {   // rendered by the scan thread: only a texture upload is left to do here
      NamePx np;
      bool have = false, later = false;
      {
        std::lock_guard<std::mutex> lk(mu);
        auto pi = namePx.find(folders[r].name);
        if (pi != namePx.end()) {
          if (upBudget > 0) { np = std::move(pi->second); namePx.erase(pi); have = true; }
          else later = true;   // ready, but this frame's upload budget is used up
        }
      }
      if (have) { upBudget--; return &names.emplace(folders[r].name, uploadText(np)).first->second; }
      if (later || namesPending) { missing = true; return nullptr; }   // ready next frame / still coming from the scan thread: do not render it here too
    }
    if (budget <= 0) { missing = true; return nullptr; }
    budget--;
    return &names.emplace(folders[r].name, makeText(folders[r].name, 18 * dp)).first->second;
  };
  glEnable(GL_BLEND);
  for (int r = r0; r <= r1; r++) {
    const TextTex* t = ensure(r);
    float y = r * rowH - so;
    if (t && t->t) drawTex(t->t, roundf(16 * dp), roundf(y + (rowH - t->h) * .5f), (float) t->w, (float) t->h);
    drawTex(grayTex, 0, y + rowH - 1, (float) curW, 1);
  }
  for (int k = 1; k <= 6; k++) ensure(scrollDir > 0 ? r1 + k : r0 - k);
  glDisable(GL_BLEND);
  if (missing) dirty = true;   // keep going until every name is built
  for (int r = r0; r <= r1; r++) {   // warm the first thumbs of visible folders: opening one is instant
    const auto& items = folders[r].items;
    for (int k = 0; k < kWarm && k < (int) items.size(); k++) wantImg(items[k]);
  }
}

static void drawGrid() {
  const auto& items = folders[curFolder].items;
  int n = (int) items.size();
  int rows = (n + cols - 1) / cols;
  if (!rows) return;
  const float so = roundf(gridScroll);   // one whole-pixel offset for the entire frame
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
  auto pre = [&](int r) {   // prefetch: 4 rows ahead of the scroll direction, 2 behind
    if (r < 0 || r >= rows) return;
    for (int c = 0; c < cols; c++) { int i = r * cols + c; if (i < n) wantImg(items[i]); }
  };
  int ahead = 4 + (int) std::min(24.f, fling ? fabsf(vel) / pitch * 0.4f : 0.f);   // look ahead ~0.4 s at fling speed
  for (int k = 1; k <= ahead; k++) pre(scrollDir > 0 ? r1 + k : r0 - k);
  for (int k = 1; k <= 2; k++) pre(scrollDir > 0 ? r0 - k : r1 + k);
}

static void drawView() {
  const auto& items = folders[curFolder].items;
  int idx = items[viewPos];
  int64_t id = imgs[idx].id;
  GLuint t = 0;
  int w = 0, h = 0;
  auto fi = fulls.find(id);
  if (fi != fulls.end()) {
    t = fi->second.t; w = fi->second.w; h = fi->second.h;
  } else {
    auto it = tex.find(id);
    if (it != tex.end()) { t = it->second.t; w = it->second.w; h = it->second.h; it->second.use = frameNo; }
  }
  clampPan();   // also after rotation or when the texture changes
  static int64_t hiShownId = -1;   // photo whose hi-res texture is currently on screen (hysteresis state)
  float fw = 0, fh = 0;
  bool fit = fitSize(fw, fh);      // size at zoom 1, from the screen-sized texture: the same for every texture of this photo
  // While a finger is moving the photo or a glide is running, nothing may change under it: the hi-res decode + GPU upload
  // and the swap to the other texture (different filtering, so the picture visibly pops) wait until the gesture is over.
  const bool busy = pinching || zAnim || panFling || zGlide || (touching && moved);
  if (zoom > 1.001f) {
    if (!busy) requestHi();
    // Sharper decode as soon as it arrives (once the gesture is over). Without mipmaps a texture shown much smaller than
    // its size shimmers, so use it only once it is at most 2x larger than what is on screen. Hysteresis: once switched on
    // it stays on until 3x, so a zoom hovering around the threshold does not flip between the two textures every frame.
    if (hiT.t && hiReqId == id && fit) {
      float lim = (hiShownId == id ? 3.f : 2.f) * fw * zoom;
      bool use = kHiMips || hiT.w <= lim;
      if (busy) use = (hiShownId == id);   // mid-gesture: keep whichever texture is already on screen
      if (use) { t = hiT.t; w = hiT.w; h = hiT.h; hiShownId = id; }
      else hiShownId = -1;
    } else hiShownId = -1;
  } else hiShownId = -1;
  if (t && w > 0 && h > 0) {
    // Size from the fit size, not from each texture's own pixel size: the screen-sized and the hi-res decode round
    // to different integer sizes, which at high zoom made the photo jump a few pixels when they were swapped.
    float dw, dh;
    if (fit) { dw = fw * zoom; dh = fh * zoom; }
    else { float s = std::min((float) curW / w, (float) curH / h) * zoom; dw = w * s; dh = h * s; }
    drawTex(t, curW * .5f + panX - dw * .5f, curH * .5f + panY - dh * .5f, dw, dh);
  }
  wantImg(idx);
  if (viewPos + 1 < (int) items.size()) wantImg(items[viewPos + 1]);
  if (viewPos > 0) wantImg(items[viewPos - 1]);
}

static void drawMsg(const char* s) {
  if (msgS != s) { msgS = s; freeText(msgT); msgT = makeText(s, 16 * dp); }
  glEnable(GL_BLEND);
  drawTex(msgT.t, (curW - msgT.w) * .5f, (curH - msgT.h) * .5f, (float) msgT.w, (float) msgT.h);
  glDisable(GL_BLEND);
}

static int stN, stDrops, shN, shDrops;
static double stWorst, shWorst, stMin = 1e9, shMin;

static bool setClipboard(const std::string& text) {
  bool ok = false;
  env->PushLocalFrame(32);
  std::u16string u = toUtf16(text);
  jstring js = env->NewString((const jchar*) u.data(), (jsize) u.size());
  jclass ac = env->GetObjectClass(act);
  jobject cm = env->CallObjectMethod(act, env->GetMethodID(ac, "getSystemService", "(Ljava/lang/String;)Ljava/lang/Object;"),
                                     env->NewStringUTF("clipboard"));
  if (!env->ExceptionCheck() && cm) {
    jclass cdc = env->FindClass("android/content/ClipData");
    jobject clip = env->CallStaticObjectMethod(cdc,
        env->GetStaticMethodID(cdc, "newPlainText", "(Ljava/lang/CharSequence;Ljava/lang/CharSequence;)Landroid/content/ClipData;"),
        env->NewStringUTF("log"), js);
    if (!env->ExceptionCheck() && clip) {
      jclass cmc = env->FindClass("android/content/ClipboardManager");
      env->CallVoidMethod(cm, env->GetMethodID(cmc, "setPrimaryClip", "(Landroid/content/ClipData;)V"), clip);
      ok = !env->ExceptionCheck();
    }
  }
  if (env->ExceptionCheck()) env->ExceptionClear();
  env->PopLocalFrame(nullptr);
  return ok;
}

static std::string buildMeta() {
  char b[200];
  std::string model = "?";
  env->PushLocalFrame(16);
  jclass bc = env->FindClass("android/os/Build");
  if (bc) {
    jstring js = (jstring) env->GetStaticObjectField(bc, env->GetStaticFieldID(bc, "MODEL", "Ljava/lang/String;"));
    if (js) {
      const jchar* ch = env->GetStringChars(js, nullptr);
      model = toUtf8(ch, env->GetStringLength(js));
      env->ReleaseStringChars(js, ch);
    }
  }
  if (env->ExceptionCheck()) env->ExceptionClear();
  env->PopLocalFrame(nullptr);
  snprintf(b, sizeof b, "brute-gallery log | %s | sdk %d | %dx%d dp%.2f | panel %.0fHz | cols %d | upState %d | workers %d | thumb %d",
           model.c_str(), app->activity->sdkVersion, curW, curH, dp, panelHz, cols, (int) upState, kWorkers, kThumb);
  return b;
}

static void copyLog() {
  std::string t = buildMeta() + "\n";
  for (int i = 0; i < logCnt; i++) { t += logRing[(logHead + i) % kLogLines]; t += '\n'; }
  bool ok = setClipboard(t);
  logf(ok ? "log copied to clipboard" : "clipboard FAILED");
  copiedUntil = nowMs() + 2500;
  statsLast = 0;
  dirty = true;
}

static void drawStats() {
  static char b[160];       // overlay text of the last second
  static bool stale;        // b holds text that is not rendered into statsT yet
  double now = nowMs();
  if (now - statsLast > 1000) {
    statsLast = now;
    shN = stN; shWorst = stWorst; shDrops = stDrops; shMin = stMin < 1e8 ? stMin : 0;
    stN = stDrops = 0; stWorst = 0; stMin = 1e9;
    snprintf(b, sizeof b, "1st %.0f | cpu %.1f | tex %d | %dfps min %.1f worst %.1f drops %d",
             firstThumb, cpuAvg, (int) tex.size(), shN, shMin, shWorst, shDrops);
    if (shN >= 5) {
      int64_t dn = decN.exchange(0), du = decUs.exchange(0), dm = decMaxUs.exchange(0), un = upN.exchange(0), uu = upUs.exchange(0);
      int64_t fdn = fdN.exchange(0), fdu = fdUs.exchange(0), fdm = fdMaxUs.exchange(0);
      size_t pend = 0, dq = 0;
      {
        std::unique_lock<std::mutex> lk(mu, std::try_to_lock);
        if (lk.owns_lock()) { pend = pending.size(); dq = done.size(); }
      }
      logf("fps%d min%.1f worst%.1f drops%d | tex%d pend%zu doneQ%zu | dec n%lld avg%.1f max%.1f ms | up n%lld avg%.1f ms | lat avg%.1f max%.1f ms | full n%lld avg%.0f max%.0f ms | v%d fl%d",
           shN, shMin, shWorst, shDrops, (int) tex.size(), pend, dq, (long long) dn, dn ? du / 1000.0 / dn : 0.0, dm / 1000.0,
           (long long) un, un ? uu / 1000.0 / un : 0.0, latN ? latSum / latN : 0.0, latMax, (long long) fdn, fdn ? fdu / 1000.0 / fdn : 0.0, fdm / 1000.0, view, (int) fling);
      latSum = latMax = 0; latN = 0; dropLines = 0;
    }
    if (copiedUntil > now) { size_t l = strlen(b); snprintf(b + l, sizeof b - l, "  [LOG COPIED]"); }
    stale = true;
  }
  // Native bitmap font: a few tens of microseconds and no Java objects. It still waits for a gesture to end, so a
  // texture upload can never land inside a frame of a slow pan or zoom; the on-screen text only lags during a gesture.
  if (stale && (!statsT.t || !(touching || fling || panFling || zAnim || zGlide))) {
    statsT = makeTextNative(b, std::max(1, (int) lroundf(dp * 0.8f)), statsT.t);   // native: no JNI, no Java garbage
    stale = false;
  }
  if (!statsT.t) return;
  drawTex(statsT.t, 0, 0, (float) statsT.w, (float) statsT.h);   // background is part of the bitmap: one quad, no blending
}

static void frame(int64_t vsyncNs) {
  if (surf == EGL_NO_SURFACE) return;
  // Touch events wait in the input queue until the looper gets to them, which can be right AFTER this
  // vsync callback: the frame is then drawn from a finger position one frame old. Reading the queue
  // here makes every frame use the newest finger position.
  if (app->inputQueue) app->inputPollSource.process(app, &app->inputPollSource);
  applyTouch(vsyncNs);   // finger position resampled to this frame (see the touch resampling block above onInput)
  if (!pinching && pinchFr > 0) {   // a pinch just ended: one summary line
    logf("pinch: %d frames, %d held (no newer finger sample), worst frame gap %.1f ms, zoom now %.2f", pinchFr, pinchHeld, pinchWorst, zoom);
    pinchFr = pinchHeld = 0;
    pinchWorst = 0;
  }
  double t0 = nowMs();
  EGLint w = 0, h = 0;
  eglQuerySurface(dpy, surf, EGL_WIDTH, &w);
  eglQuerySurface(dpy, surf, EGL_HEIGHT, &h);
  if (w != curW || h != curH) { curW = w; curH = h; dirty = true; }
  metrics();

  double pa = nowMs();
  if (permitted && needScan) {
    needScan = false;
    double g0 = nowMs();
    int64_t g = mediaGen();   // read before the scan starts, so a change during the scan triggers the next one
    double gms = nowMs() - g0;
    if (scanned && g >= 0 && g == lastGen) logf("scan skipped: media unchanged (gen %lld, check took %.1f ms)", (long long) g, gms);
    else if (startScan()) { pendingGen = g; scanStartMs = nowMs(); }
  }
  applyScan();
  if (drain()) dirty = true;
  if (view != LIST && curFolder >= (int) folders.size()) view = LIST;
  double pb = nowMs();

  if (fling) {
    float t = std::max(0.f, (float) ((vsyncNs - flingT0) / 1e9));   // time since lift-off, on the vsync clock
    bool end = t >= flingDur;
    float f = end ? 1.f : 1.f - powf(1.f - t / flingDur, kDecel);
    float cur = (view == LIST) ? listScroll : gridScroll;
    float want = flingS0 + flingDist * f - cur;
    float got = scrollBy(want);
    vel = end ? 0.f : flingV0 * powf(1.f - t / flingDur, kDecel - 1.f);   // current speed: the prefetch looks ahead with it
    if (fabsf(got - want) > 0.5f) startBounce(vel, vsyncNs);   // hit the top/bottom: carry the speed into the spring
    else if (end) { fling = false; vel = 0; }
    dirty = true;
  }
  if (bounce && view != VIEW) {
    float x, v;
    spring(bX0, bV0, std::max(0.f, (float) ((vsyncNs - bT0) / 1e9)), x, v);
    if (fabsf(x) < .5f && fabsf(v) < 20.f * dp) { x = 0; bounce = false; }
    ((view == LIST) ? listScroll : gridScroll) = bEdge + x;
    dirty = true;
  } else {
    bounce = false;
  }
  float fw, fh;
  if (panFling && view == VIEW && fitSize(fw, fh)) {   // pan momentum, on the vsync clock like the list fling
    float t = std::max(0.f, (float) ((vsyncNs - pfT0) / 1e9));
    bool rx = stepAxis(pax, panX, pfX0, pfDX, std::max(0.f, (fw * zoom - curW) * .5f), t);
    bool ry = stepAxis(pay, panY, pfY0, pfDY, std::max(0.f, (fh * zoom - curH) * .5f), t);
    if (rx && ry) { panFling = false; clampPan(); }
    dirty = true;
  } else {
    panFling = false;
  }
  if (zGlide && view == VIEW && fitSize(fw, fh)) stepGlide(vsyncNs, fw, fh); else zGlide = false;
  if (zAnim && view == VIEW) stepZoomAnim(vsyncNs); else zAnim = false;
  if (!dirty) return;
  dirty = false;
  frameNo++;
  {
    double raw = lastVs ? (vsyncNs - lastVs) / 1e6 : 0;
    lastVs = vsyncNs;
    if (pinching && raw > pinchWorst) pinchWorst = raw;
    if (raw > 1 && raw < 50) {
      stN++;
      if (raw < stMin) stMin = raw;
      if (raw > stWorst) stWorst = raw;
      if (stMin < 1e8 && raw > stMin * 1.5 && (touching || fling)) {
        stDrops++;
        if (dropLines++ < 3)
          logf("DROP %.1fms | prev frame: drain %.1f draw %.1f pub %.1f stats %.1f swap %.1f | v%d fl%d touch%d", raw, pDrain, pDraw, pPub, pStat, pSwap,
               view, (int) fling, (int) touching);
      }
    }
  }
  if (touching && moved) { double l = t0 - evMs; if (l >= 0 && l < 200) { latSum += l; latN++; if (l > latMax) latMax = l; } }
  if (view != VIEW && !touching && !bounce) scrollBy(0);   // clamp (also after rotation / rescan)

  glViewport(0, 0, curW, curH);
  float bg = view == VIEW ? 0.f : 0.06f;
  glClearColor(bg, bg, bg, 1);
  glClear(GL_COLOR_BUFFER_BIT);
  glUniform2f(uScr, (float) curW, (float) curH);

  if (!permitted) drawMsg("Allow photo access in Settings");
  else if (scanned && folders.empty()) drawMsg("No images found");
  else if (view == LIST) drawList();
  else if (view == GRID) drawGrid();
  else drawView();
  double pc = nowMs();
  publishWanted();
  double pd = nowMs();

  cpuAvg = cpuAvg * 0.9 + (nowMs() - t0) * 0.1;
  double ps = nowMs();
  if (kStats) drawStats();
  double pe = nowMs();
  eglSwapBuffers(dpy, surf);
  pDrain = pb - pa; pDraw = pc - pb; pPub = pd - pc; pStat = pe - ps; pSwap = nowMs() - pe;
  if (touching || fling || bounce || panFling || zAnim || zGlide) dirty = true;   // keep frames continuous while dragging/flinging/gliding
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
  a->onInputEvent = onInput;
  a->activity->vm->AttachCurrentThread(&env, nullptr);
  act = a->activity->clazz;
  mainLooper = ALooper_forThread();
  int dens = AConfiguration_getDensity(a->config);
  if (dens > 0 && dens < 1000) dp = dens / 160.f;

  const std::string base = a->activity->internalDataPath ? a->activity->internalDataPath : "/data/local/tmp";
  cacheDir = base + "/t" + std::to_string(kThumb);   // the size is part of the name: a new size never reuses blurry old thumbs
  mkdir(cacheDir.c_str(), 0755);
  std::thread(purgeOldCache, base + "/t").detach();   // the previous 256 px cache

  std::vector<std::thread> ws;
  for (int i = 0; i < kWorkers; i++) ws.emplace_back(worker, i);

  permitted = hasPerm();
  needScan = permitted;

  while (!a->destroyRequested) {
    if (!permitted && hasPerm()) { permitted = true; needScan = true; dirty = true; }
    int timeout = permitted ? -1 : 300;
    int ev;
    android_poll_source* src;
    while (ALooper_pollOnce(timeout, nullptr, &ev, (void**) &src) >= 0) {
      if (src) src->process(a, src);
      timeout = 0;
    }
    if (a->destroyRequested) break;
    postVsync();   // frame() runs on the next vsync, never on input timing
  }

  {
    std::lock_guard<std::mutex> lk(mu);
    quitting = true;
  }
  cv.notify_all();
  cvUp.notify_all();
  for (auto& t : ws) t.join();
  if (upT.joinable()) upT.join();
  _exit(0);   // all state is static: always start fresh next launch
}
