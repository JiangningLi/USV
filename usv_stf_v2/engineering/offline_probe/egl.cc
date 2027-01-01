#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GL/gl.h>
#include <cstdio>
#include <cstring>
int main() {
  auto devices =
      (PFNEGLQUERYDEVICESEXTPROC)eglGetProcAddress("eglQueryDevicesEXT");
  auto platform = (PFNEGLGETPLATFORMDISPLAYEXTPROC)eglGetProcAddress(
      "eglGetPlatformDisplayEXT");
  auto attrib = (PFNEGLQUERYDEVICEATTRIBEXTPROC)eglGetProcAddress(
      "eglQueryDeviceAttribEXT");
  if (!devices || !platform || !attrib)
    return 2;
  EGLDeviceEXT ds[16];
  EGLint n = 0;
  if (!devices(16, ds, &n))
    return 3;
  int passes = 0;
  for (int i = 0; i < n; ++i) {
    EGLAttrib id = -1;
    attrib(ds[i], EGL_CUDA_DEVICE_NV, &id);
    EGLDisplay d = platform(EGL_PLATFORM_DEVICE_EXT, ds[i], nullptr);
    EGLint major = 0, minor = 0, k = 0;
    EGLConfig config;
    EGLint attrs[] = {EGL_SURFACE_TYPE,
                      EGL_PBUFFER_BIT,
                      EGL_RENDERABLE_TYPE,
                      EGL_OPENGL_BIT,
                      EGL_RED_SIZE,
                      8,
                      EGL_GREEN_SIZE,
                      8,
                      EGL_BLUE_SIZE,
                      8,
                      EGL_NONE};
    EGLint pa[] = {EGL_WIDTH, 32, EGL_HEIGHT, 32, EGL_NONE};
    if (!eglInitialize(d, &major, &minor) || !eglBindAPI(EGL_OPENGL_API) ||
        !eglChooseConfig(d, attrs, &config, 1, &k) || !k) {
      printf("fail dev %d\n", i);
      continue;
    }
    auto s = eglCreatePbufferSurface(d, config, pa);
    auto c = eglCreateContext(d, config, EGL_NO_CONTEXT, nullptr);
    if (!eglMakeCurrent(d, s, s, c)) {
      puts("context fail");
      continue;
    }
    glClearColor(.25, .5, .75, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    unsigned char p[4] = {};
    glReadPixels(2, 2, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, p);
    printf("dev=%d cuda=%ld egl=%d.%d vendor=%s renderer=%s GL=%s "
           "readback=%u,%u,%u\n",
           i, (long)id, major, minor, eglQueryString(d, EGL_VENDOR),
           glGetString(GL_RENDERER), glGetString(GL_VERSION), p[0], p[1], p[2]);
    if (id >= 0 && p[0] == 64 && (p[1] == 127 || p[1] == 128) && p[2] == 191)
      ++passes;
    eglMakeCurrent(d, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
    eglDestroySurface(d, s);
    eglDestroyContext(d, c);
    eglTerminate(d);
  }
  return passes >= 2 ? 0 : 1;
}
