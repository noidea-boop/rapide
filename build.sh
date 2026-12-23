#!/data/data/com.termux/files/usr/bin/bash
# Build Rapide in Termux, no Gradle:  bash build.sh
set -e
cd "$(dirname "$0")"
SDK=${ANDROID_HOME:-$HOME/android-sdk}
JAR=$SDK/platforms/android-35/android.jar
OUT=build-termux; GLUE=$OUT/glue; LIB=$OUT/apk/lib/arm64-v8a
mkdir -p $GLUE $LIB

# one-time download of Google's native_app_glue (Apache 2.0)
for f in android_native_app_glue.c android_native_app_glue.h; do
  [ -s $GLUE/$f ] && continue
  curl -fsSL "https://android.googlesource.com/platform/ndk/+/master/sources/android/native_app_glue/$f?format=TEXT" > $GLUE/$f.b64
  base64 -d $GLUE/$f.b64 > $GLUE/$f
done

# one-time download of the EGL / GLES headers, which Termux lacks (from AOSP)
INC=$OUT/include
for f in EGL/egl.h EGL/eglext.h EGL/eglplatform.h KHR/khrplatform.h GLES2/gl2.h GLES2/gl2ext.h GLES2/gl2platform.h GLES3/gl3.h GLES3/gl3platform.h; do
  [ -s $INC/$f ] && continue
  echo "fetching $f"
  mkdir -p $INC/$(dirname $f)
  curl -fsSL "https://android.googlesource.com/platform/frameworks/native/+/master/opengl/include/$f?format=TEXT" > $GLUE/tmp.b64
  base64 -d $GLUE/tmp.b64 > $INC/$f
done

T=--target=aarch64-linux-android30
S=/system/lib64   # link against the phone's own libraries, never Termux's desktop-style GL ones
[ $GLUE/glue.o -nt $GLUE/android_native_app_glue.c ] || clang $T -O2 -fPIC -c $GLUE/android_native_app_glue.c -o $GLUE/glue.o
link() {
  clang++ $T -std=c++17 -O3 -fPIC -shared "$@" -I$GLUE -I$INC app/src/main/cpp/main.cpp $GLUE/glue.o -o $LIB/libgallery.so \
    -u ANativeActivity_onCreate -Wl,-z,max-page-size=16384 $S/libandroid.so $S/libnativewindow.so $S/liblog.so $S/libEGL.so $S/libGLESv3.so $S/libjnigraphics.so
}
echo compiling...
rm -f $LIB/*.so
if ! link -static-libstdc++ 2>$OUT/errors.txt; then
  echo "first attempt failed (see $OUT/errors.txt), retrying with the shared C++ library"
  link
  cp $PREFIX/lib/libc++_shared.so $LIB/
fi

sed 's/<manifest /<manifest package="dev.brute.gallery" /' app/src/main/AndroidManifest.xml > $OUT/AndroidManifest.xml
aapt2 link -o $OUT/unsigned.apk --manifest $OUT/AndroidManifest.xml -I $JAR \
  --min-sdk-version 30 --target-sdk-version 34 --version-code $(($(date +%s) / 60)) --version-name local
(cd $OUT/apk && zip -qr ../unsigned.apk lib)
apksigner sign --ks app/brute.keystore --ks-pass pass:bruteapp --ks-key-alias brute --key-pass pass:bruteapp \
  --out $OUT/rapide.apk $OUT/unsigned.apk
cp $OUT/rapide.apk ~/storage/shared/rapide.apk
echo "done: rapide.apk in phone storage"
termux-open ~/storage/shared/rapide.apk || true
