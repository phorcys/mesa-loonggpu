/* SPDX-License-Identifier: MIT */
#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GLES2/gl2.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <time.h>

static long long now_ns(clockid_t clock_id)
{
   struct timespec ts;
   if (clock_gettime(clock_id, &ts) != 0)
      exit(6);
   return ts.tv_sec * 1000000000LL + ts.tv_nsec;
}

static GLuint compile(GLenum stage, const char *path)
{
   FILE *f = fopen(path, "rb");
   if (!f || fseek(f, 0, SEEK_END)) return 0;
   long len = ftell(f);
   if (len < 1 || len > 1 << 20 || fseek(f, 0, SEEK_SET)) return 0;
   char *buf = malloc(len + 1);
   if (!buf || (long)fread(buf, 1, len, f) != len) return 0;
   fclose(f);
   buf[len] = 0;
   GLuint s = glCreateShader(stage);
   const GLchar *text = buf;
   glShaderSource(s, 1, &text, NULL);
   free(buf);
   glCompileShader(s);
   GLint ok;
   glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
   if (!ok) {
      char log[2048];
      glGetShaderInfoLog(s, sizeof(log), NULL, log);
      fprintf(stderr, "%s: %s\n", path, log);
      return 0;
   }
   return s;
}

int main(void)
{
   EGLDisplay d = eglGetPlatformDisplay(EGL_PLATFORM_SURFACELESS_MESA, EGL_DEFAULT_DISPLAY, NULL);
   if (d == EGL_NO_DISPLAY || !eglInitialize(d, NULL, NULL)) {
      fprintf(stderr, "eglInitialize 0x%x\n", eglGetError());
      return 1;
   }
   EGLint config_attrs[] = {EGL_RENDERABLE_TYPE, EGL_OPENGL_ES2_BIT,
                            EGL_SURFACE_TYPE, EGL_PBUFFER_BIT, EGL_NONE};
   EGLConfig config;
   EGLint count;
   if (!eglChooseConfig(d, config_attrs, &config, 1, &count) || count < 1) return 2;
   EGLint ctx_attrs[] = {EGL_CONTEXT_CLIENT_VERSION, 2, EGL_NONE};
   if (!eglBindAPI(EGL_OPENGL_ES_API)) return 2;
   EGLContext ctx = eglCreateContext(d, config, EGL_NO_CONTEXT, ctx_attrs);
   if (ctx == EGL_NO_CONTEXT || !eglMakeCurrent(d, EGL_NO_SURFACE, EGL_NO_SURFACE, ctx)) {
      fprintf(stderr, "eglCreateContext/eglMakeCurrent 0x%x\n", eglGetError());
      return 2;
   }
   const char *renderer = (const char *)glGetString(GL_RENDERER);
   printf("renderer=%s version=%s\n", renderer, glGetString(GL_VERSION));
   if (!renderer || !(strstr(renderer, "LG200") || strstr(renderer, "LoongGPU"))) return 3;
   GLuint vs = compile(GL_VERTEX_SHADER, "program.vert");
   GLuint fs = compile(GL_FRAGMENT_SHADER, "program.frag");
   if (!vs || !fs) return 4;
   GLuint prog = glCreateProgram();
   glAttachShader(prog, vs);
   glAttachShader(prog, fs);
   long long cpu = now_ns(CLOCK_PROCESS_CPUTIME_ID);
   long long wall = now_ns(CLOCK_MONOTONIC);
   glLinkProgram(prog);
   wall = now_ns(CLOCK_MONOTONIC) - wall;
   cpu = now_ns(CLOCK_PROCESS_CPUTIME_ID) - cpu;
   printf("glLinkProgram cpu_ns=%lld wall_ns=%lld\n", cpu, wall);
   GLint ok = GL_FALSE, attributes = -1, uniforms = -1;
   glGetProgramiv(prog, GL_LINK_STATUS, &ok);
   if (!ok) {
      char log[2048];
      glGetProgramInfoLog(prog, sizeof(log), NULL, log);
      fprintf(stderr, "glLinkProgram: %s\n", log);
   } else {
      glUseProgram(prog);
      glGetProgramiv(prog, GL_ACTIVE_ATTRIBUTES, &attributes);
      glGetProgramiv(prog, GL_ACTIVE_UNIFORMS, &uniforms);
   }
   printf("linked=%d active_attributes=%d active_uniforms=%d error=0x%x\n",
          ok, attributes, uniforms, glGetError());
   FILE *maps = fopen("/proc/self/maps","r");
   if (maps) {
      char line[4096];
      while (fgets(line, sizeof(line), maps)) {
         if (strstr(line, "r-xp") && (strstr(line, "libgallium") || strstr(line, "libEGL_mesa")))
            printf("mapping %s", line);
      }
      fclose(maps);
   }
   glDeleteProgram(prog);
   glDeleteShader(vs);
   glDeleteShader(fs);
   eglMakeCurrent(d,EGL_NO_SURFACE,EGL_NO_SURFACE,EGL_NO_CONTEXT);
   eglDestroyContext(d,ctx);
   eglTerminate(d);
   return ok == GL_TRUE && attributes > 0 && uniforms > 0 ? 0 : 5;
}
