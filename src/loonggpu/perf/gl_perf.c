/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 *
 * loonggpu_gl_perf - GPU-side timing for the LCO shader corpus.
 *
 * Why this exists: the compiler's own metrics (code size, register peaks,
 * spill bytes) say what the compiler produced, not what the GPU does with it.
 * This programs runs the same corpus on the hardware and reports the GPU time
 * of one draw, measured with GL_TIME_ELAPSED (a hardware timestamp written by
 * the command processor into a query buffer, not a host clock), together with a
 * checksum of the rendered pixels so a timing win cannot hide a wrong picture.
 *
 * The workload is deliberately shader-shaped: no vertex buffers, no uploads in
 * the loop, one draw per sample and a fixed framebuffer, so the difference
 * between two runs of the same case is the shader binary.
 *
 * Usage:
 *   loonggpu_gl_perf --corpus DIR [options]
 *     --corpus DIR     directory holding cases.tsv and the shaders
 *     --case NAME      run one case (repeatable)
 *     --draws N        draws per timing sample (default 20)
 *     --reps N         timing samples (default 5)
 *     --warmup N       draws before the first sample (default 10)
 *     --csv            write the result table to stdout instead of comments
 *     --no-verify      skip the pixel checksum
 *
 * The output is one line per case:
 *   case=NAME mode=fs size=640x360 draws=20 reps=5 gpu_ns=123456 gpu_ns_px=0.53
 *        min_ns=... max_ns=... hash=... sum_r=... sum_g=... sum_b=... sum_a=...
 *        status=ok
 *
 * The checksum is an FNV-1a hash over the RGBA8 readback plus per-channel
 * sums.  The sums tolerate the last-bit differences a scheduler change may
 * produce; the hash says whether the picture changed at all.
 */

#define GL_GLEXT_PROTOTYPES 1
#include <GL/gl.h>
#include <GL/glext.h>
#include <GL/glx.h>
#include <X11/Xlib.h>

#include <math.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define MAX_CASES 128
#define MAX_TEXTURES 8

struct perf_case {
   char name[64];
   char vs[96];
   char fs[96];
   char mode[16];   /* fs | mesh | inst */
   int width;
   int height;
   int count;       /* mesh: grid cells, inst: instances, fs: ignored */
   int mrt;         /* number of render targets */
   int depth_test;
};

static struct perf_case cases[MAX_CASES];
static int case_count;

static Display *dpy;
static GLXContext ctx;
static GLXDrawable drawable;

static GLuint fbo;
static GLuint color_tex[4];
static GLuint depth_rbo;
static GLuint depth_tex;
static GLuint textures[MAX_TEXTURES];
static GLuint vao;
static int fb_width = 640;
static int fb_height = 360;
static bool dump_samples;

static void
die(const char *what)
{
   fprintf(stderr, "loonggpu_gl_perf: %s\n", what);
   exit(1);
}

static double
monotonic_ns(void)
{
   struct timespec ts;
   clock_gettime(CLOCK_MONOTONIC, &ts);
   return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;
}

static int
cmp_double(const void *a, const void *b)
{
   const double x = *(const double *)a, y = *(const double *)b;
   return (x > y) - (x < y);
}

static char *
read_file(const char *path)
{
   FILE *f = fopen(path, "rb");
   if (!f) {
      fprintf(stderr, "loonggpu_gl_perf: cannot open %s\n", path);
      return NULL;
   }
   fseek(f, 0, SEEK_END);
   long size = ftell(f);
   fseek(f, 0, SEEK_SET);
   char *data = malloc((size_t)size + 1);
   if (!data || fread(data, 1, (size_t)size, f) != (size_t)size) {
      fclose(f);
      free(data);
      return NULL;
   }
   data[size] = 0;
   fclose(f);
   return data;
}

static GLuint
compile_shader(GLenum type, const char *source, const char *name)
{
   GLuint shader = glCreateShader(type);
   glShaderSource(shader, 1, &source, NULL);
   glCompileShader(shader);
   GLint ok = 0;
   glGetShaderiv(shader, GL_COMPILE_STATUS, &ok);
   if (!ok) {
      char log[8192];
      glGetShaderInfoLog(shader, sizeof(log), NULL, log);
      fprintf(stderr, "loonggpu_gl_perf: %s: %s\n", name, log);
      glDeleteShader(shader);
      return 0;
   }
   return shader;
}

static GLuint
build_program(const struct perf_case *c, const char *dir)
{
   char path[512];
   snprintf(path, sizeof(path), "%s/%s", dir, c->vs);
   char *vs_src = read_file(path);
   if (!vs_src)
      return 0;
   snprintf(path, sizeof(path), "%s/%s", dir, c->fs);
   char *fs_src = read_file(path);
   if (!fs_src) {
      free(vs_src);
      return 0;
   }
   GLuint vs = compile_shader(GL_VERTEX_SHADER, vs_src, c->vs);
   GLuint fs = compile_shader(GL_FRAGMENT_SHADER, fs_src, c->fs);
   free(vs_src);
   free(fs_src);
   if (!vs || !fs)
      return 0;
   GLuint prog = glCreateProgram();
   glAttachShader(prog, vs);
   glAttachShader(prog, fs);
   glLinkProgram(prog);
   glDeleteShader(vs);
   glDeleteShader(fs);
   GLint ok = 0;
   glGetProgramiv(prog, GL_LINK_STATUS, &ok);
   if (!ok) {
      char log[8192];
      glGetProgramInfoLog(prog, sizeof(log), NULL, log);
      fprintf(stderr, "loonggpu_gl_perf: %s link: %s\n", c->name, log);
      glDeleteProgram(prog);
      return 0;
   }
   return prog;
}

static void
fill_texture(unsigned char *pixels, int size, unsigned seed)
{
   unsigned state = seed | 1u;
   for (int i = 0; i < size * size; i++) {
      state = state * 1664525u + 1013904223u;
      pixels[i * 4 + 0] = (unsigned char)(state >> 24);
      state = state * 1664525u + 1013904223u;
      pixels[i * 4 + 1] = (unsigned char)(state >> 24);
      state = state * 1664525u + 1013904223u;
      pixels[i * 4 + 2] = (unsigned char)(state >> 24);
      state = state * 1664525u + 1013904223u;
      pixels[i * 4 + 3] = (unsigned char)(state >> 24);
   }
}

static void
setup_scene(void)
{
   const int tex_size = 256;
   unsigned char *pixels = malloc((size_t)tex_size * tex_size * 4);
   if (!pixels)
      die("out of memory");

   for (int i = 0; i < MAX_TEXTURES; i++) {
      glActiveTexture(GL_TEXTURE0 + i);
      glGenTextures(1, &textures[i]);
      glBindTexture(GL_TEXTURE_2D, textures[i]);
      glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
      glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
      glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT);
      glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT);
      fill_texture(pixels, tex_size, 0x9e3779b9u + (unsigned)i * 0x85ebca6bu);
      glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, tex_size, tex_size, 0,
                   GL_RGBA, GL_UNSIGNED_BYTE, pixels);
   }

   /* A depth texture with a smooth deterministic ramp, sampled by the cases
    * that do depth work.  It is never attached to the framebuffer, so no
    * shader reads what it is writing. */
   const int depth_size = 512;
   float *depth = malloc((size_t)depth_size * depth_size * sizeof(float));
   if (!depth)
      die("out of memory");
   for (int y = 0; y < depth_size; y++)
      for (int x = 0; x < depth_size; x++)
         depth[y * depth_size + x] =
            0.05f + 0.9f * (0.5f + 0.5f * (float)sin((double)x * 0.02) *
                                        (float)cos((double)y * 0.013));
   glActiveTexture(GL_TEXTURE0 + MAX_TEXTURES);
   glGenTextures(1, &depth_tex);
   glBindTexture(GL_TEXTURE_2D, depth_tex);
   glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
   glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
   glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
   glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
   glTexImage2D(GL_TEXTURE_2D, 0, GL_DEPTH_COMPONENT24, depth_size, depth_size,
                0, GL_DEPTH_COMPONENT, GL_FLOAT, depth);
   free(depth);
   free(pixels);

   glGenTextures(4, color_tex);
   for (int i = 0; i < 4; i++) {
      glBindTexture(GL_TEXTURE_2D, color_tex[i]);
      glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
      glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
      glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, fb_width, fb_height, 0,
                   GL_RGBA, GL_UNSIGNED_BYTE, NULL);
   }
   glGenRenderbuffers(1, &depth_rbo);
   glBindRenderbuffer(GL_RENDERBUFFER, depth_rbo);
   glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH_COMPONENT24,
                         fb_width, fb_height);

   glGenFramebuffers(1, &fbo);
   glGenVertexArrays(1, &vao);
   glDisable(GL_BLEND);
   glDisable(GL_DITHER);
   glDisable(GL_SCISSOR_TEST);
   glDisable(GL_CULL_FACE);
}

static void
bind_case_framebuffer(const struct perf_case *c)
{
   glBindFramebuffer(GL_FRAMEBUFFER, fbo);
   for (int i = 0; i < 4; i++) {
      const bool used = i < c->mrt;
      glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0 + i,
                             GL_TEXTURE_2D, used ? color_tex[i] : 0, 0);
   }
   glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT,
                             GL_RENDERBUFFER, depth_rbo);
   const GLenum buffers[4] = { GL_COLOR_ATTACHMENT0, GL_COLOR_ATTACHMENT1,
                               GL_COLOR_ATTACHMENT2, GL_COLOR_ATTACHMENT3 };
   glDrawBuffers(c->mrt, buffers);
   const GLenum status = glCheckFramebufferStatus(GL_FRAMEBUFFER);
   if (status != GL_FRAMEBUFFER_COMPLETE) {
      fprintf(stderr, "loonggpu_gl_perf: %s: framebuffer incomplete (0x%x)\n",
              c->name, status);
      return;
   }
   if (c->depth_test) {
      glEnable(GL_DEPTH_TEST);
      glDepthFunc(GL_LESS);
   } else {
      glDisable(GL_DEPTH_TEST);
   }
}

/* Bind the samplers by name and set the shared uniforms. */
static void
set_program_state(GLuint prog, const struct perf_case *c)
{
   glUseProgram(prog);
   for (int i = 0; i < MAX_TEXTURES; i++) {
      char name[16];
      snprintf(name, sizeof(name), "t%d", i);
      const GLint location = glGetUniformLocation(prog, name);
      if (location >= 0) {
         glActiveTexture(GL_TEXTURE0 + i);
         glBindTexture(GL_TEXTURE_2D, textures[i]);
         glUniform1i(location, i);
      }
   }
   const GLint depth_location = glGetUniformLocation(prog, "t_depth");
   if (depth_location >= 0) {
      glActiveTexture(GL_TEXTURE0 + MAX_TEXTURES);
      glBindTexture(GL_TEXTURE_2D, depth_tex);
      glUniform1i(depth_location, MAX_TEXTURES);
   }
   const GLint res = glGetUniformLocation(prog, "u_resolution");
   if (res >= 0)
      glUniform2f(res, (float)c->width, (float)c->height);
   const GLint grid = glGetUniformLocation(prog, "u_grid");
   if (grid >= 0) {
      const double cells = c->count > 0 ? (double)c->count : 1024.0;
      const double side = floor(sqrt(cells));
      glUniform2f(grid, (float)side, (float)side);
   }
   const GLint time = glGetUniformLocation(prog, "u_time");
   if (time >= 0)
      glUniform1f(time, 0.5f);
   const GLint frame = glGetUniformLocation(prog, "u_frame");
   if (frame >= 0)
      glUniform1i(frame, 0);
   const GLint params = glGetUniformLocation(prog, "u_params");
   if (params >= 0)
      glUniform4f(params, 1.0f, 2.0f, 3.0f, 4.0f);
}

static void
draw_case(const struct perf_case *c)
{
   glBindVertexArray(vao);
   if (!strcmp(c->mode, "mesh")) {
      const double cells = c->count > 0 ? (double)c->count : 1024.0;
      const int side = (int)floor(sqrt(cells));
      glDrawArrays(GL_TRIANGLES, 0, side * side * 6);
   } else if (!strcmp(c->mode, "inst")) {
      glDrawArraysInstanced(GL_TRIANGLES, 0, 3, c->count > 0 ? c->count : 1);
   } else {
      glDrawArrays(GL_TRIANGLES, 0, 3);
   }
}

struct sums {
   unsigned long long r, g, b, a;
   unsigned long long hash;
};

static struct sums
read_sums(const struct perf_case *c)
{
   struct sums s = { 0, 0, 0, 0, 1469598103934665603ull };
   const size_t count = (size_t)c->width * c->height;
   unsigned char *pixels = malloc(count * 4);
   if (!pixels)
      die("out of memory");
   for (int i = 0; i < c->mrt; i++) {
      glReadBuffer(GL_COLOR_ATTACHMENT0 + i);
      glReadPixels(0, 0, c->width, c->height, GL_RGBA, GL_UNSIGNED_BYTE,
                   pixels);
      for (size_t p = 0; p < count; p++) {
         s.r += pixels[p * 4 + 0];
         s.g += pixels[p * 4 + 1];
         s.b += pixels[p * 4 + 2];
         s.a += pixels[p * 4 + 3];
         for (int k = 0; k < 4; k++) {
            s.hash ^= pixels[p * 4 + k];
            s.hash *= 1099511628211ull;
         }
      }
   }
   free(pixels);
   return s;
}

static void
run_case(const struct perf_case *c, const char *dir, int draws, int reps,
         int warmup, double target_ns, bool verify, bool csv)
{
   GLuint prog = build_program(c, dir);
   if (!prog) {
      printf("case=%s status=build-failed\n", c->name);
      return;
   }
   glViewport(0, 0, c->width, c->height);
   set_program_state(prog, c);
   bind_case_framebuffer(c);

   const GLenum clear_buffers[4] = { GL_COLOR_ATTACHMENT0, GL_COLOR_ATTACHMENT1,
                                     GL_COLOR_ATTACHMENT2, GL_COLOR_ATTACHMENT3 };
   (void)clear_buffers;
   for (int i = 0; i < warmup; i++) {
      glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
      glClearDepth(1.0);
      glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
      draw_case(c);
   }

   double samples[64];
   int sample_count = 0;
   GLuint query = 0;
   glGenQueries(1, &query);

   /* A query bracket has to be long enough that the timestamp granularity and
    * the submission cost are small against it; a 150 us case measured over ten
    * draws is 1.5 ms, which is inside the noise.  Estimate the per-draw cost
    * once and then choose the draw count that makes a sample about
    * target_ns long. */
   if (draws <= 0) {
      const int probe_draws = 3;
      glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
      glBeginQuery(GL_TIME_ELAPSED, query);
      for (int i = 0; i < probe_draws; i++)
         draw_case(c);
      glEndQuery(GL_TIME_ELAPSED);
      GLint ready = 0;
      const double probe_deadline = monotonic_ns() + 60e9;
      while (!ready && monotonic_ns() < probe_deadline)
         glGetQueryObjectiv(query, GL_QUERY_RESULT_AVAILABLE, &ready);
      GLuint64 ns = 0;
      if (ready)
         glGetQueryObjectui64v(query, GL_QUERY_RESULT, &ns);
      const double per_draw = ns ? (double)ns / probe_draws : 0.0;
      draws = per_draw > 0.0 ? (int)(target_ns / per_draw) : 1;
      if (draws < 1)
         draws = 1;
      if (draws > 4000)
         draws = 4000;
      for (int i = 0; i < warmup; i++) {
         glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
         draw_case(c);
      }
   }
   for (int r = 0; r < reps && r < 64; r++) {
      glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
      glClearDepth(1.0);
      glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
      glBeginQuery(GL_TIME_ELAPSED, query);
      for (int i = 0; i < draws; i++)
         draw_case(c);
      glEndQuery(GL_TIME_ELAPSED);
      /* A draw the driver refuses produces no query result: wait for it with a
       * deadline instead of spinning forever (a forced-spill sweep used to hang
       * here instead of reporting the refusal). */
      GLint ready = 0;
      const double deadline = monotonic_ns() + 60e9;
      while (!ready && monotonic_ns() < deadline)
         glGetQueryObjectiv(query, GL_QUERY_RESULT_AVAILABLE, &ready);
      if (!ready) {
         fprintf(stderr, "loonggpu_gl_perf: %s: no query result after 60 s\n",
                 c->name);
         break;
      }
      GLuint64 ns = 0;
      glGetQueryObjectui64v(query, GL_QUERY_RESULT, &ns);
      if (ns == 0)
         break;
      samples[sample_count++] = (double)ns / draws;
   }
   glDeleteQueries(1, &query);

   const GLenum error = glGetError();
   struct sums s = { 0, 0, 0, 0, 0 };
   if (verify) {
      glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
      glClearDepth(1.0);
      glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
      draw_case(c);
      glFinish();
      s = read_sums(c);
   }
   glUseProgram(0);
   glDeleteProgram(prog);

   const char *status = error ? "gl-error" : sample_count ? "ok" : "no-query";
   if (!sample_count) {
      if (csv)
         printf("%s,%s,%dx%d,%d,%d,0,0,0,%016llx,%llu,%llu,%llu,%llu\n",
                c->name, c->mode, c->width, c->height, draws, reps,
                s.hash, s.r, s.g, s.b, s.a);
      else
         printf("case=%s mode=%s size=%dx%d status=%s hash=%016llx\n", c->name,
                c->mode, c->width, c->height, status, s.hash);
      return;
   }
   double ordered[64];
   memcpy(ordered, samples, (size_t)sample_count * sizeof(double));
   if (dump_samples) {
      fprintf(stderr, "%s draws=%d samples:", c->name, draws);
      for (int i = 0; i < sample_count; i++)
         fprintf(stderr, " %.0f", samples[i]);
      fprintf(stderr, "\n");
   }
   qsort(ordered, (size_t)sample_count, sizeof(double), cmp_double);
   const double best = ordered[0];
   const double median = ordered[sample_count / 2];
   const double worst = ordered[sample_count - 1];
   double mean = 0.0;
   for (int i = 0; i < sample_count; i++)
      mean += samples[i];
   mean /= sample_count;
   const double pixels = (double)c->width * c->height;

   if (csv) {
      printf("%s,%s,%dx%d,%d,%d,%.1f,%.4f,%016llx,%llu,%llu,%llu,%llu\n",
             c->name, c->mode, c->width, c->height, draws, reps, best,
             best / pixels, s.hash, s.r, s.g, s.b, s.a);
   } else {
      printf("case=%-14s mode=%-4s size=%dx%d draws=%d reps=%d "
             "gpu_ns=%.1f (min %.1f med %.1f max %.1f) gpu_ns_px=%.4f "
             "hash=%016llx sums=%llu,%llu,%llu,%llu status=%s\n",
             c->name, c->mode, c->width, c->height, draws, sample_count,
             mean, best, median, worst, best / pixels, s.hash, s.r, s.g, s.b, s.a,
             status);
   }
}

static bool
parse_manifest(const char *dir)
{
   char path[512];
   snprintf(path, sizeof(path), "%s/cases.tsv", dir);
   FILE *f = fopen(path, "r");
   if (!f) {
      fprintf(stderr, "loonggpu_gl_perf: cannot open %s\n", path);
      return false;
   }
   char line[512];
   while (fgets(line, sizeof(line), f)) {
      if (line[0] == '#' || line[0] == '\n')
         continue;
      struct perf_case c = { 0 };
      char mode[32] = "";
      if (sscanf(line, "%63s %95s %95s %15s %d %d %d %31s", c.name, c.vs, c.fs,
                 c.mode, &c.width, &c.height, &c.count, mode) < 7)
         continue;
      if (!strcmp(c.name, "name"))
         continue;   /* header */
      c.mrt = 1;
      c.depth_test = 0;
      if (strstr(mode, "mrt4"))
         c.mrt = 4;
      if (strstr(mode, "depth"))
         c.depth_test = 1;
      if (strlen(c.mode) == 0)
         strcpy(c.mode, "fs");
      if (c.width > fb_width || c.height > fb_height) {
         fprintf(stderr, "loonggpu_gl_perf: %s is larger than %dx%d\n", c.name,
                 fb_width, fb_height);
         fclose(f);
         return false;
      }
      cases[case_count++] = c;
      if (case_count == MAX_CASES)
         break;
   }
   fclose(f);
   return case_count > 0;
}

int
main(int argc, char **argv)
{
   const char *corpus = ".";
   const char *only[16];
   int only_count = 0;
   int draws = 0, reps = 5, warmup = 10;
   double target_ms = 50.0;
   bool verify = true, csv = false;

   for (int i = 1; i < argc; i++) {
      if (!strcmp(argv[i], "--corpus") && i + 1 < argc)
         corpus = argv[++i];
      else if (!strcmp(argv[i], "--case") && i + 1 < argc && only_count < 16)
         only[only_count++] = argv[++i];
      else if (!strcmp(argv[i], "--draws") && i + 1 < argc)
         draws = atoi(argv[++i]);
      else if (!strcmp(argv[i], "--target-ms") && i + 1 < argc)
         target_ms = atof(argv[++i]);
      else if (!strcmp(argv[i], "--reps") && i + 1 < argc)
         reps = atoi(argv[++i]);
      else if (!strcmp(argv[i], "--warmup") && i + 1 < argc)
         warmup = atoi(argv[++i]);
      else if (!strcmp(argv[i], "--csv"))
         csv = true;
      else if (!strcmp(argv[i], "--no-verify"))
         verify = false;
      else if (!strcmp(argv[i], "--dump-samples"))
         dump_samples = true;
      else {
         fprintf(stderr,
                 "usage: %s --corpus DIR [--case NAME] [--draws N] [--reps N]"
                 " [--warmup N] [--target-ms MS] [--csv] [--no-verify]"
                 " [--dump-samples]\n",
                 argv[0]);
         return 2;
      }
   }

   dpy = XOpenDisplay(NULL);
   if (!dpy)
      die("no X display");
   const int screen = DefaultScreen(dpy);
   const int fb_attribs[] = {
      GLX_RENDER_TYPE, GLX_RGBA_BIT,
      GLX_DRAWABLE_TYPE, GLX_PBUFFER_BIT,
      GLX_RED_SIZE, 8, GLX_GREEN_SIZE, 8, GLX_BLUE_SIZE, 8, GLX_ALPHA_SIZE, 8,
      None
   };
   int config_count = 0;
   GLXFBConfig *configs = glXChooseFBConfig(dpy, screen, fb_attribs,
                                            &config_count);
   if (!configs || !config_count)
      die("no GLX framebuffer configuration");
   const int pbuffer_attribs[] = { GLX_PBUFFER_WIDTH, 64,
                                   GLX_PBUFFER_HEIGHT, 64, None };
   drawable = glXCreatePbuffer(dpy, configs[0], pbuffer_attribs);
   GLXContext (*create_context)(Display *, GLXFBConfig, GLXContext, Bool,
                                const int *) =
      (GLXContext (*)(Display *, GLXFBConfig, GLXContext, Bool, const int *))
      glXGetProcAddressARB((const GLubyte *)"glXCreateContextAttribsARB");
   if (!create_context)
      die("glXCreateContextAttribsARB is missing");
   const int context_attribs[] = {
      GLX_CONTEXT_MAJOR_VERSION_ARB, 3,
      GLX_CONTEXT_MINOR_VERSION_ARB, 3,
      GLX_CONTEXT_PROFILE_MASK_ARB, GLX_CONTEXT_CORE_PROFILE_BIT_ARB,
      None
   };
   ctx = create_context(dpy, configs[0], NULL, True, context_attribs);
   if (!ctx || !glXMakeCurrent(dpy, drawable, ctx))
      die("cannot create a 3.3 core context");

   if (getenv("LCO_PERF_SIZE")) {
      int w = 0, h = 0;
      if (sscanf(getenv("LCO_PERF_SIZE"), "%dx%d", &w, &h) == 2 && w > 0 && h > 0) {
         fb_width = w;
         fb_height = h;
      }
   }
   if (!parse_manifest(corpus))
      return 2;
   setup_scene();
   if (!csv)
      printf("# renderer=%s corpus=%s\n", (const char *)glGetString(GL_RENDERER),
             corpus);
   for (int i = 0; i < case_count; i++) {
      if (only_count) {
         bool found = false;
         for (int k = 0; k < only_count; k++)
            if (!strcmp(only[k], cases[i].name))
               found = true;
         if (!found)
            continue;
      }
      run_case(&cases[i], corpus, draws, reps, warmup, target_ms * 1e6,
               verify, csv);
   }
   glXMakeCurrent(dpy, None, NULL);
   return 0;
}
