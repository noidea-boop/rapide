cmake_minimum_required(VERSION 3.22)
project(gallery C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(GLUE ${ANDROID_NDK}/sources/android/native_app_glue)
add_library(glue STATIC ${GLUE}/android_native_app_glue.c)
target_include_directories(glue PUBLIC ${GLUE})

add_library(gallery SHARED main.cpp)
target_compile_options(gallery PRIVATE -O3)
# keep the glue's entry point; 16 KB page alignment for newer devices
set_target_properties(gallery PROPERTIES
    LINK_FLAGS "-u ANativeActivity_onCreate -Wl,-z,max-page-size=16384")
target_link_libraries(gallery glue android nativewindow log EGL GLESv3 jnigraphics)
