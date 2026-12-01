/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "compiler/nir/nir_builder.h"
#include "loonggpu/common/loong_cmd.h"
#include "loong_context.h"
#include "loong_draw.h"
#include "loong_program.h"
#include "loong_resource.h"
#include "loong_screen.h"
#include "loong/drm/loong_drm_public.h"
#include "pipe/p_state.h"
#include "util/u_inlines.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

/* The draw path separates "build the state" from "emit the record that
 * carries it" (whether the record is a full block or a batched delta is a
 * batching decision).  These tests assert on the emitted bytes, so they take
 * the full-block form. */
static bool
test_build_full_ib(struct pipe_context *ctx, const struct pipe_draw_info *info,
                   const struct pipe_draw_start_count_bias *draw, uint32_t *ib,
                   size_t ib_capacity_dwords, size_t *ib_dwords, char *error,
                   size_t error_size)
{
   struct loong_cmd_draw_state state;
   loong_cmd_draw_state_init(&state);
   if (!loong_draw_build_state(ctx, info, draw, &state, error,
                                        error_size))
      return false;
   return loong_cmd_emit_full_state(&state, ib, ib_capacity_dwords, ib_dwords);
}

struct draw_fixture {
   struct pipe_screen *screen;
   struct pipe_context *ctx;
   struct pipe_resource *target;
   void *vs;
   void *fs;
   void *blend;
   void *rasterizer;
   void *depth_stencil;
   uint32_t ib[LOONG_FULL_STATE_IB_DWORDS];
   size_t ib_dwords;
   uint8_t *shader;
   size_t shader_size;
   uint8_t *input;
   uint8_t *expected;
   size_t image_size;
   bool vendor_control;
};

static nir_shader *
build_vs(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options, "LG200 allowlisted fullscreen VS");
   nir_def *id = nir_load_vertex_id(&b);
   nir_def *x = nir_bcsel(&b, nir_ieq_imm(&b, id, 2),
                          nir_imm_float(&b, 3.0f),
                          nir_imm_float(&b, -1.0f));
   nir_def *y = nir_bcsel(&b, nir_ieq_imm(&b, id, 1),
                          nir_imm_float(&b, 3.0f),
                          nir_imm_float(&b, -1.0f));
   nir_store_output(&b,
                    nir_vec4(&b, x, y, nir_imm_float(&b, 0.0f),
                             nir_imm_float(&b, 1.0f)),
                    nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = VARYING_SLOT_POS);
   return b.shader;
}

static nir_shader *
build_fs(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "LG200 allowlisted constant FS");
   nir_store_output(&b, nir_imm_vec4(&b, 0.125f, 0.25f, 0.5f, 1.0f),
                    nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_COLOR);
   return b.shader;
}

static bool
read_exact_file(const char *path, void *data, size_t size)
{
   struct stat st;
   if (stat(path, &st) || st.st_size != size)
      return false;
   FILE *fp = fopen(path, "rb");
   if (!fp)
      return false;
   bool ok = fread(data, 1, size, fp) == size;
   ok &= fclose(fp) == 0;
   return ok;
}

static bool
install_vendor_control(struct draw_fixture *fixture, const char *vs_path,
                       const char *fs_path)
{
   struct loong_context *ctx = loong_context(fixture->ctx);
   struct loong_shader_variant *vs =
      (struct loong_shader_variant *)ctx->prepared_vs;
   struct loong_shader_variant *fs =
      (struct loong_shader_variant *)ctx->prepared_fs;
   struct loong_winsys *ws = loong_screen(fixture->screen)->ws;
   /* The upload maps whole device-alignment pages of tail past the code (see
    * LOONG_SHADER_FETCH_TAIL_PAGES), so the BO dumps this test compares
    * against must be the mapped size rather than a fixed 16 KiB;
    * read_exact_file below enforces that each dump matches its mapping. */
   if (vs->upload.alloc_size != fs->upload.alloc_size)
      return false;
   uint8_t captured_code[104 + 128];
   void *vs_map = NULL, *fs_map = NULL;
   if (ws->bo_map(vs->upload.bo, &vs_map) || !vs_map)
      return false;
   bool ok = read_exact_file(vs_path, vs_map, vs->upload.alloc_size);
   if (ok)
      memcpy(captured_code, vs_map, 104);
   ok &= ws->bo_unmap(vs->upload.bo) == 0;
   if (!ok || ws->bo_map(fs->upload.bo, &fs_map) || !fs_map)
      return false;
   ok = read_exact_file(fs_path, fs_map, fs->upload.alloc_size);
   if (ok)
      memcpy(captured_code + 104, fs_map, 128);
   ok &= ws->bo_unmap(fs->upload.bo) == 0;
   if (!ok)
      return false;

   vs->binary.code_size = 104;
   vs->binary.info.binary_size = 104;
   vs->binary.info.num_sgprs = 16;
   vs->binary.info.num_vgprs = 8;
   vs->binary.info.export_channels = 4;
   vs->binary.info.writes_position = true;
   memset(&vs->binary.info.varying_outputs, 0,
          sizeof(vs->binary.info.varying_outputs));
   fs->binary.code_size = 128;
   fs->binary.info.binary_size = 128;
   fs->binary.info.num_sgprs = 16;
   fs->binary.info.num_vgprs = 16;
   fs->binary.info.ps_input_addr = 0xf077;
   fs->binary.info.ps_input_ena = 0x20;
   fs->binary.info.export_channels = 2;
   memset(&fs->binary.info.varying_inputs, 0,
          sizeof(fs->binary.info.varying_inputs));

   const struct pipe_draw_info info = {
      .mode = MESA_PRIM_TRIANGLES,
      .instance_count = 1,
   };
   const struct pipe_draw_start_count_bias draw = {.count = 3};
   char error[160] = {0};
   if (!test_build_full_ib(
          fixture->ctx, &info, &draw, fixture->ib, ARRAY_SIZE(fixture->ib),
          &fixture->ib_dwords, error, sizeof(error)))
      return false;

   free(fixture->shader);
   const uint32_t header[] = {
      UINT32_C(0x4c434f42), 104, 128, UINT32_C(0x56454e44),
   };
   fixture->shader_size = sizeof(header) + 104 + 128;
   fixture->shader = malloc(fixture->shader_size);
   if (!fixture->shader)
      return false;
   memcpy(fixture->shader, header, sizeof(header));
   memcpy(fixture->shader + sizeof(header), captured_code,
          sizeof(captured_code));
   for (unsigned y = 0; y < 4; y++) {
      uint8_t *row = fixture->expected + y * loong_resource(fixture->target)->stride;
      for (unsigned x = 0; x < 4; x++) {
         row[x * 4 + 0] = 51;
         row[x * 4 + 1] = 102;
         row[x * 4 + 2] = 153;
         row[x * 4 + 3] = 255;
      }
   }
   fixture->vendor_control = true;
   return true;
}

static bool
write_file(const char *dir, const char *name, const void *data, size_t size)
{
   char path[PATH_MAX];
   if (snprintf(path, sizeof(path), "%s/%s", dir, name) >= sizeof(path))
      return false;
   FILE *fp = fopen(path, "wb");
   if (!fp)
      return false;
   bool ok = fwrite(data, 1, size, fp) == size;
   ok &= fclose(fp) == 0;
   return ok;
}

static bool
file_matches(const char *dir, const char *name, const void *data, size_t size)
{
   char path[PATH_MAX];
   struct stat st;
   if (snprintf(path, sizeof(path), "%s/%s", dir, name) >= sizeof(path) ||
       stat(path, &st) || st.st_size != size)
      return false;
   FILE *fp = fopen(path, "rb");
   if (!fp)
      return false;
   uint8_t *readback = malloc(size);
   bool ok = readback && fread(readback, 1, size, fp) == size &&
             memcmp(readback, data, size) == 0;
   ok &= fclose(fp) == 0;
   free(readback);
   return ok;
}

static void
fixture_finish(struct draw_fixture *fixture)
{
   if (fixture->ctx) {
      fixture->ctx->set_framebuffer_state(fixture->ctx, NULL);
      fixture->ctx->bind_blend_state(fixture->ctx, NULL);
      fixture->ctx->bind_rasterizer_state(fixture->ctx, NULL);
      fixture->ctx->bind_depth_stencil_alpha_state(fixture->ctx, NULL);
      if (fixture->vs)
         fixture->ctx->delete_vs_state(fixture->ctx, fixture->vs);
      if (fixture->fs)
         fixture->ctx->delete_fs_state(fixture->ctx, fixture->fs);
      if (fixture->blend)
         fixture->ctx->delete_blend_state(fixture->ctx, fixture->blend);
      if (fixture->rasterizer)
         fixture->ctx->delete_rasterizer_state(fixture->ctx,
                                               fixture->rasterizer);
      if (fixture->depth_stencil)
         fixture->ctx->delete_depth_stencil_alpha_state(
            fixture->ctx, fixture->depth_stencil);
   }
   pipe_resource_reference(&fixture->target, NULL);
   if (fixture->ctx)
      fixture->ctx->destroy(fixture->ctx);
   if (fixture->screen)
      fixture->screen->destroy(fixture->screen);
   free(fixture->shader);
   free(fixture->input);
   free(fixture->expected);
   memset(fixture, 0, sizeof(*fixture));
}

static bool
fixture_init(struct draw_fixture *fixture, const char *render_node)
{
   memset(fixture, 0, sizeof(*fixture));
   int fd = open(render_node, O_RDWR | O_CLOEXEC);
   if (fd < 0)
      return false;
   fixture->screen = loong_drm_screen_create(fd, NULL);
   close(fd);
   if (!fixture->screen)
      return false;
   fixture->ctx = fixture->screen->context_create(fixture->screen, NULL, 0);
   if (!fixture->ctx)
      return false;

   struct pipe_resource tmpl = {
      .target = PIPE_TEXTURE_2D,
      .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      .width0 = 4,
      .height0 = 4,
      .depth0 = 1,
      .array_size = 1,
      .usage = PIPE_USAGE_DEFAULT,
      .bind = PIPE_BIND_RENDER_TARGET | PIPE_BIND_LINEAR,
   };
   fixture->target = fixture->screen->resource_create(fixture->screen, &tmpl);
   if (!fixture->target)
      return false;
   struct loong_resource *target = loong_resource(fixture->target);
   fixture->image_size = target->layout_size;
   fixture->input = calloc(1, fixture->image_size);
   fixture->expected = calloc(1, fixture->image_size);
   if (!fixture->input || !fixture->expected)
      return false;
   for (unsigned y = 0; y < 4; y++) {
      uint8_t *row = fixture->expected + y * target->stride;
      for (unsigned x = 0; x < 4; x++) {
         row[x * 4 + 0] = 32;
         row[x * 4 + 1] = 64;
         row[x * 4 + 2] = 128;
         row[x * 4 + 3] = 255;
      }
   }

   struct pipe_box box = {.width = 4, .height = 4, .depth = 1};
   struct pipe_transfer *transfer = NULL;
   void *map = fixture->ctx->texture_map(
      fixture->ctx, fixture->target, 0, PIPE_MAP_WRITE, &box, &transfer);
   if (!map || !transfer)
      return false;
   for (unsigned y = 0; y < 4; y++)
      memset((uint8_t *)map + y * transfer->stride, 0, transfer->stride);
   fixture->ctx->texture_unmap(fixture->ctx, transfer);

   struct pipe_shader_state vs_cso = {
      .type = PIPE_SHADER_IR_NIR,
      .ir.nir = build_vs(),
   };
   struct pipe_shader_state fs_cso = {
      .type = PIPE_SHADER_IR_NIR,
      .ir.nir = build_fs(),
   };
   fixture->vs = fixture->ctx->create_vs_state(fixture->ctx, &vs_cso);
   fixture->fs = fixture->ctx->create_fs_state(fixture->ctx, &fs_cso);
   if (!fixture->vs || !fixture->fs)
      return false;
   fixture->ctx->bind_vs_state(fixture->ctx, fixture->vs);
   fixture->ctx->bind_fs_state(fixture->ctx, fixture->fs);

   const struct pipe_framebuffer_state framebuffer = {
      .width = 4,
      .height = 4,
      .nr_cbufs = 1,
      .cbufs[0] = {
         .format = PIPE_FORMAT_R8G8B8A8_UNORM,
         .texture = fixture->target,
      },
   };
   fixture->ctx->set_framebuffer_state(fixture->ctx, &framebuffer);

   const struct pipe_blend_state blend = {
      .rt[0].colormask = 0xf,
   };
   const struct pipe_rasterizer_state rasterizer = {
      .front_ccw = true,
      .fill_front = PIPE_POLYGON_MODE_FILL,
      .fill_back = PIPE_POLYGON_MODE_FILL,
      .depth_clip_near = true,
      .depth_clip_far = true,
      .line_stipple_pattern = UINT16_MAX,
      .line_width = 1.0f,
      .point_size = 1.0f,
   };
   const struct pipe_depth_stencil_alpha_state depth_stencil = {0};
   const struct pipe_viewport_state viewport = {
      .scale = {2.0f, -2.0f, 0.5f},
      .translate = {2.0f, -2.0f, 0.5f},
   };
   fixture->blend = fixture->ctx->create_blend_state(fixture->ctx, &blend);
   fixture->rasterizer =
      fixture->ctx->create_rasterizer_state(fixture->ctx, &rasterizer);
   fixture->depth_stencil = fixture->ctx->create_depth_stencil_alpha_state(
      fixture->ctx, &depth_stencil);
   if (!fixture->blend || !fixture->rasterizer || !fixture->depth_stencil)
      return false;
   fixture->ctx->bind_blend_state(fixture->ctx, fixture->blend);
   fixture->ctx->bind_rasterizer_state(fixture->ctx, fixture->rasterizer);
   fixture->ctx->bind_depth_stencil_alpha_state(fixture->ctx,
                                                 fixture->depth_stencil);
   fixture->ctx->set_viewport_states(fixture->ctx, 0, 1, &viewport);

   const struct pipe_draw_info info = {
      .mode = MESA_PRIM_TRIANGLES,
      .instance_count = 1,
   };
   const struct pipe_draw_start_count_bias draw = {.count = 3};
   char error[160] = {0};
   if (!test_build_full_ib(
          fixture->ctx, &info, &draw, fixture->ib, ARRAY_SIZE(fixture->ib),
          &fixture->ib_dwords, error, sizeof(error))) {
      fprintf(stderr, "prepare IB failed: %s\n", error);
      return false;
   }

   struct loong_context *ctx = loong_context(fixture->ctx);
   const uint32_t header[] = {
      UINT32_C(0x4c434f42),
      ctx->prepared_vs->binary.code_size,
      ctx->prepared_fs->binary.code_size,
      0,
   };
   fixture->shader_size = sizeof(header) +
                          ctx->prepared_vs->binary.code_size +
                          ctx->prepared_fs->binary.code_size;
   fixture->shader = malloc(fixture->shader_size);
   if (!fixture->shader)
      return false;
   memcpy(fixture->shader, header, sizeof(header));
   memcpy(fixture->shader + sizeof(header), ctx->prepared_vs->binary.code,
          ctx->prepared_vs->binary.code_size);
   memcpy(fixture->shader + sizeof(header) +
             ctx->prepared_vs->binary.code_size,
          ctx->prepared_fs->binary.code,
          ctx->prepared_fs->binary.code_size);
   return true;
}

static bool
write_bundle_payload(struct draw_fixture *fixture, const char *bundle)
{
   if (mkdir(bundle, 0755) && errno != EEXIST)
      return false;
   char resources[1024];
   const char *shader_name =
      fixture->vendor_control ? "vendor-vs-fs-control" : "lco-vs-fs";
   const char *shader_source =
      fixture->vendor_control
         ? "captured closed-driver VS/FS BO control"
         : "Mesa LCO reviewed VS/FS pair";
   int length = snprintf(
      resources, sizeof(resources),
      "resource\trole\tsize_bytes\talignment_bytes\taccess\tsource_ref\n"
      "%s\tshader\t%zu\t8\trx\t%s\n"
      "full-state-ib\tpacket\t%zu\t16384\trx\tdocs/mesa/14-lg200-host-command-bootstrap.md\n"
      "rgba8-initial\tinput\t%zu\t64\tr\tzero-initialized linear RT\n"
      "rgba8-result\tresult\t%zu\t64\trw\t4x4 RGBA8 pixel oracle\n",
      shader_name, fixture->shader_size, shader_source,
      fixture->ib_dwords * sizeof(uint32_t),
      fixture->image_size, fixture->image_size);
   return length > 0 && length < sizeof(resources) &&
          write_file(bundle, "shader.bin", fixture->shader,
                     fixture->shader_size) &&
          write_file(bundle, "packet.bin", fixture->ib,
                     fixture->ib_dwords * sizeof(uint32_t)) &&
          write_file(bundle, "input.bin", fixture->input,
                     fixture->image_size) &&
          write_file(bundle, "expected.bin", fixture->expected,
                     fixture->image_size) &&
          write_file(bundle, "resources.tsv", resources, length);
}

static bool
bundle_matches(struct draw_fixture *fixture, const char *bundle)
{
   return file_matches(bundle, "shader.bin", fixture->shader,
                       fixture->shader_size) &&
          file_matches(bundle, "packet.bin", fixture->ib,
                       fixture->ib_dwords * sizeof(uint32_t)) &&
          file_matches(bundle, "input.bin", fixture->input,
                       fixture->image_size) &&
          file_matches(bundle, "expected.bin", fixture->expected,
                       fixture->image_size);
}

static bool
run_preflight(const char *preflight, const char *allowlist,
              const char *bundle)
{
   pid_t pid = fork();
   if (pid < 0)
      return false;
   if (!pid) {
      execl(preflight, preflight, allowlist, bundle, (char *)NULL);
      _exit(127);
   }
   int status = 0;
   return waitpid(pid, &status, 0) == pid && WIFEXITED(status) &&
          WEXITSTATUS(status) == 0;
}

static bool
post_health_check(struct pipe_screen *screen)
{
   struct pipe_context *ctx = screen->context_create(screen, NULL, 0);
   if (!ctx)
      return false;
   uint32_t state = UINT32_MAX, hangs = UINT32_MAX;
   bool ok = !loong_context_query_reset(ctx, &state, &hangs) && !state &&
             !hangs;
   struct pipe_resource tmpl = {
      .target = PIPE_BUFFER,
      .format = PIPE_FORMAT_R8_UNORM,
      .width0 = 64,
      .height0 = 1,
      .depth0 = 1,
      .array_size = 1,
      .bind = PIPE_BIND_VERTEX_BUFFER,
   };
   struct pipe_resource *buffer = screen->resource_create(screen, &tmpl);
   struct pipe_box box = {.width = 64, .height = 1, .depth = 1};
   struct pipe_transfer *transfer = NULL;
   uint8_t *map = buffer ? ctx->buffer_map(
                             ctx, buffer, 0, PIPE_MAP_WRITE, &box, &transfer)
                         : NULL;
   ok &= map && transfer;
   if (map)
      memset(map, 0x5a, 64);
   if (transfer)
      ctx->buffer_unmap(ctx, transfer);
   pipe_resource_reference(&buffer, NULL);
   ctx->destroy(ctx);
   return ok;
}

int
main(int argc, char **argv)
{
   bool control = argc > 1 &&
                  (!strcmp(argv[1], "--prepare-control") ||
                   !strcmp(argv[1], "--run-control"));
   bool run = argc > 1 &&
              (!strcmp(argv[1], "--run") ||
               !strcmp(argv[1], "--run-control"));
   unsigned expected_argc = control ? (run ? 8 : 6) : (run ? 6 : 4);
   if (argc != expected_argc) {
      fprintf(stderr,
              "usage: %s --prepare RENDER_NODE BUNDLE\n"
              "       %s --run RENDER_NODE BUNDLE ALLOWLIST PREFLIGHT\n"
              "       %s --prepare-control RENDER_NODE BUNDLE VS_BO FS_BO\n"
              "       %s --run-control RENDER_NODE BUNDLE ALLOWLIST PREFLIGHT VS_BO FS_BO\n",
              argv[0], argv[0], argv[0], argv[0]);
      return 2;
   }
   if (!run && strcmp(argv[1], "--prepare") &&
       strcmp(argv[1], "--prepare-control"))
      return 2;

   struct draw_fixture fixture;
   if (!fixture_init(&fixture, argv[2])) {
      fprintf(stderr, "failed to build reviewed draw fixture\n");
      fixture_finish(&fixture);
      return 1;
   }
   if (control) {
      unsigned path_index = run ? 6 : 4;
      if (!install_vendor_control(&fixture, argv[path_index],
                                  argv[path_index + 1])) {
         fprintf(stderr, "failed to install captured vendor shader control\n");
         fixture_finish(&fixture);
         return 1;
      }
   }

   if (!run) {
      bool ok = write_bundle_payload(&fixture, argv[3]);
      fixture_finish(&fixture);
      if (!ok) {
         fprintf(stderr, "failed to write draw bundle payload\n");
         return 1;
      }
      printf("reviewed draw bundle payload prepared; no submission performed\n");
      return 0;
   }

   if (!bundle_matches(&fixture, argv[3]) ||
       !run_preflight(argv[5], argv[4], argv[3])) {
      fprintf(stderr, "draw bundle or allowlist preflight rejected; no submission\n");
      fixture_finish(&fixture);
      return 1;
   }

   const struct pipe_draw_info info = {
      .mode = MESA_PRIM_TRIANGLES,
      .instance_count = 1,
   };
   const struct pipe_draw_start_count_bias draw = {.count = 3};
   fixture.ctx->draw_vbo(fixture.ctx, &info, 0, NULL, &draw, 1);
   if (loong_context(fixture.ctx)->lost) {
      fprintf(stderr, "draw timed out or faulted; campaign stopped\n");
      fixture_finish(&fixture);
      return 1;
   }

   struct pipe_box box = {.width = 4, .height = 4, .depth = 1};
   struct pipe_transfer *transfer = NULL;
   uint8_t *map = fixture.ctx->texture_map(
      fixture.ctx, fixture.target, 0, PIPE_MAP_READ, &box, &transfer);
   bool pixels_ok = map && transfer;
   struct loong_resource *target = loong_resource(fixture.target);
   uint8_t *actual = calloc(1, fixture.image_size);
   pixels_ok &= actual != NULL;
   for (unsigned y = 0; pixels_ok && y < 4; y++) {
      memcpy(actual + y * target->stride, map + y * transfer->stride,
             target->stride);
      pixels_ok &= memcmp(map + y * transfer->stride,
                          fixture.expected + y * target->stride,
                          target->stride) == 0;
   }
   if (actual)
      write_file(argv[3], "actual.bin", actual, fixture.image_size);
   if (transfer)
      fixture.ctx->texture_unmap(fixture.ctx, transfer);
   uint32_t state = UINT32_MAX, hangs = UINT32_MAX;
   bool reset_ok = !loong_context_query_reset(fixture.ctx, &state, &hangs) &&
                   !state && !hangs;
   bool health_ok = post_health_check(fixture.screen);
   fixture_finish(&fixture);

   if (!pixels_ok || !reset_ok || !health_ok) {
      fprintf(stderr,
              "draw verification failed: pixels=%d reset=%d health=%d state=%u hangs=%u\n",
              pixels_ok, reset_ok, health_ok, state, hangs);
      if (actual) {
         fprintf(stderr, "actual first row:");
         for (unsigned i = 0; i < 16; i++)
            fprintf(stderr, " %02x", actual[i]);
         fprintf(stderr, "\n");
      }
      free(actual);
      return 1;
   }
   free(actual);
   printf("allowlisted %s VS/FS draw passed: 4x4 RGBA8, reset clean, post-health clean\n",
          control ? "vendor-control" : "LCO");
   return 0;
}
