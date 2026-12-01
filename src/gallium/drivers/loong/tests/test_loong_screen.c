/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

/* Screen contract and failure-injection tests.  Everything the driver promises
 * at screen scope, pinned on the mock winsys:
 *
 *  - the capabilities and format table the hardware tuple allows (including
 *    the ones deliberately NOT advertised: per-sample shading, the inert
 *    anisotropic filter, legacy alpha test and GL_CLAMP);
 *  - independent screens own private border tables and locks;
 *  - the device-global occlusion counter stays advertised, with the contract
 *    boundary that explains why;
 *  - anisotropy stays off because the encoding is inert;
 *  - a failing screen init unwinds every object and does not take the
 *    caller's winsys, and a retry succeeds;
 *  - the CS-context creation failure rolls the Gallium context back.
 *
 * Uses no GPU: screen failures and an isolated reset-query context run on
 * the host winsys fixture. */

#include "loong_context.h"
#include "loong_debug.h"
#include "loong_descriptor.h"
#include "loong_resource.h"
#include "loong_resource_format.h"
#include "loong_screen.h"
#include "loong_state.h"
#include "loong_test_mock.h"

#include "loonggpu/common/loong_cmd.h"
#include "loonggpu/compiler/lco_compile.h"

#include "util/simple_mtx.h"
#include "util/u_inlines.h"

#include <stdint.h>
#include <stdio.h>
#include <string.h>

static void
test_screen_contract(struct mock_winsys *mock, struct pipe_screen *screen)
{
/* Keep the persistent variant cache out of the unit suite: every counter
 * below is then a function of this process only. */
loong_screen(screen)->shader_cache_ops = &loong_test_deny_cache_ops;
CHECK(screen->caps.graphics, "submit-capable screen advertises graphics");
CHECK(!screen->caps.buffer_map_persistent_coherent,
      "screen overrides the default persistent CPU/GPU access capability");
/* Per-sample shading is deliberately NOT advertised: the
 * gl_SampleID/gl_SamplePosition lowering does not coexist with the
 * vertex-stage cube-shadow emulation yet.  With the cap off the frontend
 * leaves those variables undefined instead of handing the shader an
 * unlowered per-sample value. */
CHECK(!screen->caps.sample_shading,
      "screen does not advertise per-sample shading while the lowering is reverted");
/* Screens own separate tables and locks, even when the allocation sequences
 * happen to use the same numeric address in independent VM namespaces. */
struct mock_winsys a, b;
mock_winsys_init(&a); mock_winsys_init(&b);
a.next_gpu_va = UINT64_C(0x04004000);
b.next_gpu_va = UINT64_C(0x123456000);
struct pipe_screen *sa = loong_screen_create(&a.base);
struct pipe_screen *sb = loong_screen_create(&b.base);
CHECK(sa && sb, "two independent screens initialize border tables");
if (sa && sb) {
   struct loong_screen *la = loong_screen(sa), *lb = loong_screen(sb);
   CHECK(la->border_color_bo != lb->border_color_bo &&
         la->border_color_va != lb->border_color_va &&
         la->border_color_lock != lb->border_color_lock &&
         la->border_color_address == UINT64_C(0x04004000) &&
         lb->border_color_address == UINT64_C(0x123456000) &&
         !a.va_fixed_allocs && !b.va_fixed_allocs,
         "private border BO, VA and lock, no fixed address reservation");
}
if (sa && sb) {
   struct mock_bo *ba = (struct mock_bo *)loong_screen(sa)->border_color_bo;
   struct mock_bo *bb = (struct mock_bo *)loong_screen(sb)->border_color_bo;
   CHECK(ba->gpu_address == loong_screen(sa)->border_color_address &&
         bb->gpu_address == loong_screen(sb)->border_color_address,
         "private table mappings use the allocator's GPU addresses");
   const uint32_t texel = 0x1234abcd;
   CHECK(loong_screen_write_border_entry(loong_screen(sa), 2,
                                         &texel, sizeof(texel)) &&
         memcmp(ba->data + 0x20, &texel, sizeof(texel)) == 0 &&
         *(uint32_t *)(bb->data + 0x20) == 0,
         "writing one screen's table cannot modify another screen");
   sa->destroy(sa);
   sa = NULL;
   CHECK(b.bo_destroys == 0 && bb->gpu_address == UINT64_C(0x123456000),
         "destroying one screen preserves the other's mapping and backing");
}
if (sa) sa->destroy(sa);
if (sb) sb->destroy(sb);
CHECK(a.bo_creates == a.bo_destroys && b.bo_creates == b.bo_destroys,
      "each screen retires its own border backing");

/* Every private-table preparation failure must unwind and allow retry. */
for (unsigned failure = 0; failure < 5; ++failure) {
   struct mock_winsys failed;
   mock_winsys_init(&failed);
   failed.fail_bo_create = failure == 0;
   failed.fail_bo_map = failure == 1;
   failed.null_bo_map = failure == 2;
   failed.fail_va_alloc = failure == 3;
   failed.fail_va_map = failure == 4;
   struct pipe_screen *attempt = loong_screen_create(&failed.base);
   CHECK(!attempt && !failed.destroys &&
         failed.bo_creates == failed.bo_destroys &&
         failed.va_allocs == failed.va_frees,
         "border preparation failure releases owned resources, not winsys");
   if (attempt)
      attempt->destroy(attempt);
   failed.fail_bo_create = failed.fail_bo_map = failed.null_bo_map = false;
   failed.fail_va_alloc = failed.fail_va_map = false;
   attempt = loong_screen_create(&failed.base);
   CHECK(attempt != NULL, "screen retries after each border preparation failure");
   if (attempt)
      attempt->destroy(attempt);
   CHECK(failed.bo_creates == failed.bo_destroys &&
         failed.va_allocs == failed.va_frees && failed.destroys == 1,
         "retry destroys each private backing and reservation exactly once");
}

/* The hardware occlusion counter is device-global, and both remedies are
 * worse than the gap: a begin->end gate deadlocks single-threaded
 * multi-context clients, and dropping the cap removes
 * EXT_occlusion_query_boolean, which ES 3.0 core GL_ANY_SAMPLES_PASSED is
 * validated against.  Pin the cap so turning it off needs that analysis. */
CHECK(screen->caps.occlusion_query,
      "the ES3-required occlusion query capability stays advertised");

/* The anisotropy encoding is inert on this hardware, so the capability must
 * not be advertised.  The state tracker then falls back to isotropic sampling,
 * which is what the hardware does. */
CHECK(!screen->caps.anisotropic_filter &&
         screen->caps.max_texture_anisotropy == 1.0f,
      "screen does not advertise the inert anisotropic filter");

/* A failing screen init has to unwind everything it created - including
 * context_lock and the glsl type singleton reference - and it must not destroy
 * the caller's winsys, because loong_screen_create takes ownership of it only
 * on success.  A failed border-table allocation is the reachable init failure
 * here. */
struct mock_winsys g215_mock;
mock_winsys_init(&g215_mock);
g215_mock.fail_bo_create = true;
struct pipe_screen *g215_failed = loong_screen_create(&g215_mock.base);
g215_mock.fail_bo_create = false;
CHECK(!g215_failed && g215_mock.destroys == 0 && g215_mock.bo_creates == 0 &&
         g215_mock.va_allocs == 0,
      "a failed screen create unwinds without taking the winsys");
struct pipe_screen *g215_recovered = loong_screen_create(&g215_mock.base);
CHECK(g215_recovered != NULL,
      "screen create succeeds again after a failed init unwind");
if (g215_recovered)
   g215_recovered->destroy(g215_recovered);
CHECK(g215_mock.destroys == 1 &&
         g215_mock.bo_creates == g215_mock.bo_destroys &&
         g215_mock.va_allocs == g215_mock.va_frees,
      "the recovered screen releases exactly the objects it created");
CHECK(screen->caps.texture_multisample &&
         screen->caps.no_msaa_resolve_scaled &&
         screen->is_format_supported(
            screen, PIPE_FORMAT_R8G8B8A8_UNORM, PIPE_TEXTURE_2D, 4, 4,
            PIPE_BIND_RENDER_TARGET) &&
         screen->is_format_supported(
            screen, PIPE_FORMAT_R8G8B8A8_UNORM, PIPE_TEXTURE_2D, 4, 4,
            PIPE_BIND_SAMPLER_VIEW) &&
         !screen->is_format_supported(
            screen, PIPE_FORMAT_R8G8B8A8_UNORM, PIPE_TEXTURE_2D, 2, 2,
            PIPE_BIND_RENDER_TARGET) &&
         !screen->is_format_supported(
            screen, PIPE_FORMAT_R8G8B8A8_UNORM, PIPE_TEXTURE_2D, 8, 8,
            PIPE_BIND_RENDER_TARGET) &&
         screen->is_format_supported(
            screen, PIPE_FORMAT_R8G8B8A8_UNORM, PIPE_TEXTURE_2D_ARRAY,
            4, 4, PIPE_BIND_RENDER_TARGET) &&
         screen->is_format_supported(
            screen, PIPE_FORMAT_B8G8R8X8_UNORM, PIPE_TEXTURE_2D_ARRAY,
            4, 4, PIPE_BIND_RENDER_TARGET) &&
         /* The 4x MSAA arm carries every sampled uncompressed format, not
          * just the 8-bit RGBA carriers: float/unorm/snorm carriers work at 2x
          * and 4x on 2D and 2D-array targets and texelFetch correctly, and
          * loong_msaa_layout sizes the sample rows from the storage block
          * size. */
         screen->is_format_supported(
            screen, PIPE_FORMAT_B8G8R8A8_UNORM, PIPE_TEXTURE_2D, 4, 4,
            PIPE_BIND_RENDER_TARGET) &&
         screen->is_format_supported(
            screen, PIPE_FORMAT_R16G16B16A16_FLOAT, PIPE_TEXTURE_2D, 4, 4,
            PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW) &&
         screen->is_format_supported(
            screen, PIPE_FORMAT_R32G32B32A32_FLOAT, PIPE_TEXTURE_2D_ARRAY,
            4, 4, PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW),
      "screen exposes the reviewed 4x MSAA color and MSAA-array tuple");
CHECK(!screen->caps.alpha_test,
      "screen lowers legacy alpha test into the fragment shader");
CHECK(!screen->caps.gl_clamp,
      "screen lowers legacy GL_CLAMP instead of using an unsupported sampler enum");
CHECK(screen->caps.dest_surface_srgb_control,
      "screen exposes the reviewed dynamic sRGB attachment conversion");
CHECK(screen->caps.max_render_targets == 8 &&
         screen->caps.indep_blend_enable &&
         screen->caps.indep_blend_func &&
         screen->caps.mixed_framebuffer_sizes &&
         screen->shader_caps[MESA_SHADER_FRAGMENT].max_outputs == 8 &&
         screen->shader_caps[MESA_SHADER_VERTEX].max_inputs == 16,
      "screen exposes the eight reviewed LG200 render targets, mixed-size FBOs and 16 vertex attribs");
CHECK(screen->caps.min_point_size == 0.125f &&
         screen->caps.max_point_size == 2048.0f &&
         screen->caps.min_point_size_aa == 0.125f &&
         screen->caps.max_point_size_aa == 2048.0f &&
         screen->caps.point_size_granularity == 0.125f &&
         screen->caps.min_line_width == 0.0f &&
         screen->caps.max_line_width == 32.0f &&
         screen->caps.min_line_width_aa == 0.0f &&
         screen->caps.max_line_width_aa == 32.0f &&
         /* The sampled descriptor packs LOD bias as fixed point over
          * [-16, 15.996] and the hardware applies it arithmetically,
          * saturating at the bound mip level.  deqp derives its bias
          * expectations from this value, so advertising the GL 2.1 table
          * minimum of 2.0 makes a legal 2.047244 fail
          * KHR-GL3[0-3].texture_lod_bias. */
         screen->caps.max_texture_lod_bias == 15.0f,
      "screen exposes the closed driver point/line ranges and the measured LOD-bias range");
/* Quads do follow GL_ARB/EXT_provoking_vertex: loong_draw.c heads or tails
 * both triangles of each quad with the requested provoking vertex, and the
 * draw module's own decomposition honours the same bit (draw_pt_decompose.h
 * drops its "quads flatshade last" split once it is set).  piglit clipflat
 * reads the value this cap drives: with the cap false it expects last-vertex
 * behaviour for quads under GL_FIRST_VERTEX_CONVENTION. */
CHECK(screen->caps.quads_follow_provoking_vertex_convention,
      "screen advertises that quads follow the provoking vertex convention");
CHECK(strcmp(screen->get_name(screen), "LG200 mock winsys") == 0,
      "screen name comes from winsys");
CHECK(strcmp(screen->get_vendor(screen), "Mesa") == 0,
      "screen reports Mesa vendor");
CHECK(strcmp(screen->get_device_vendor(screen), "Loongson") == 0,
      "screen reports device vendor");
CHECK(screen->nir_options[MESA_SHADER_VERTEX] == &lco_nir_options &&
         screen->nir_options[MESA_SHADER_FRAGMENT] == &lco_nir_options,
      "screen exposes the LCO NIR contract for VS and FS");
CHECK(screen->shader_caps[MESA_SHADER_FRAGMENT].max_texture_samplers ==
         LOONG_MAX_TEXTURE_SAMPLERS &&
         screen->shader_caps[MESA_SHADER_FRAGMENT].max_sampler_views ==
            LOONG_MAX_TEXTURE_SAMPLERS,
      "screen advertises the sixteen descriptor slots implemented by LG200");
CHECK(screen->shader_caps[MESA_SHADER_FRAGMENT].max_shader_buffers ==
         LOONG_MAX_SHADER_BUFFERS &&
         screen->caps.shader_buffer_offset_alignment == 4 &&
         screen->caps.max_combined_shader_buffers ==
            LOONG_MAX_SHADER_BUFFERS &&
         /* 1 GiB, not UINT32_MAX: the GL layer reports this value *and*
          * the GLSL linker enforces it.  With UINT32_MAX the two disagree
          * (report INT_MAX, enforce UINT32_MAX), so a block one element past
          * the reported maximum still links - piglit max-ssbo-size fsexceed
          * then allocates the reported 2 GB buffer and crashes. */
         screen->caps.max_shader_buffer_size == (1u << 30),
      "screen advertises the reviewed fragment SSBO limits");
CHECK(screen->shader_caps[MESA_SHADER_VERTEX].max_const_buffer0_size ==
         LOONG_MAX_VS_CONSTANT_DATA &&
         screen->shader_caps[MESA_SHADER_FRAGMENT].max_const_buffer0_size ==
            LOONG_MAX_FS_CONSTANT_DATA,
      "screen advertises stage-specific default uniform storage");
CHECK(screen->caps.max_vertex_buffers == LOONG_MAX_VERTEX_BUFFERS,
      "screen exposes every implemented vertex-buffer binding slot");
CHECK(screen->caps.max_texture_3d_levels == 9 &&
         screen->is_format_supported(
            screen, PIPE_FORMAT_R8G8B8A8_UNORM, PIPE_TEXTURE_3D, 1, 1,
            PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_RENDER_TARGET),
      "screen exposes the reviewed 256-level 3D attachment path");
struct loong_format_info rgba = {0}, rgba_srgb = {0}, bgra = {0};
struct loong_format_info bgrx = {0}, alpha = {0}, r8 = {0}, rg8 = {0};
struct loong_format_info r16f = {0}, rg16f = {0}, rgba16f = {0};
struct loong_format_info r32f = {0}, rg32f = {0}, rgba32f = {0};
struct loong_format_info r11g11b10f = {0}, rgb10a2 = {0};
CHECK(loong_resource_get_format_info(PIPE_FORMAT_R8G8B8A8_UNORM,
                                     &rgba) &&
         loong_resource_get_format_info(PIPE_FORMAT_R8G8B8A8_SRGB,
                                        &rgba_srgb) &&
         loong_resource_get_format_info(PIPE_FORMAT_B8G8R8A8_UNORM,
                                        &bgra) &&
         loong_resource_get_format_info(PIPE_FORMAT_B8G8R8X8_UNORM,
                                        &bgrx) &&
         loong_resource_get_format_info(PIPE_FORMAT_A8_UNORM, &alpha) &&
         loong_resource_get_format_info(PIPE_FORMAT_R8_UNORM, &r8) &&
         loong_resource_get_format_info(PIPE_FORMAT_R8G8_UNORM, &rg8) &&
         loong_resource_get_format_info(PIPE_FORMAT_R16_FLOAT, &r16f) &&
         loong_resource_get_format_info(PIPE_FORMAT_R16G16_FLOAT,
                                        &rg16f) &&
         loong_resource_get_format_info(PIPE_FORMAT_R16G16B16A16_FLOAT,
                                        &rgba16f) &&
         loong_resource_get_format_info(PIPE_FORMAT_R32_FLOAT, &r32f) &&
         loong_resource_get_format_info(PIPE_FORMAT_R32G32_FLOAT,
                                        &rg32f) &&
         loong_resource_get_format_info(PIPE_FORMAT_R32G32B32A32_FLOAT,
                                        &rgba32f) &&
         loong_resource_get_format_info(PIPE_FORMAT_R11G11B10_FLOAT,
                                        &r11g11b10f) &&
         loong_resource_get_format_info(PIPE_FORMAT_R10G10B10A2_UNORM,
                                        &rgb10a2) &&
         rgba.swizzle == 0x688 &&
         rgba.fragment_output_format == 0x9 &&
         rgba_srgb.image_data_format == LG200_IMAGE_DATA_FORMAT_RGBA8 &&
         rgba_srgb.image_number_format == LG200_IMAGE_NUMBER_FORMAT_SRGB &&
         rgba_srgb.hardware_format ==
            LG200_COLOR_HARDWARE_FORMAT_RGBA8_SRGB &&
         rgba_srgb.fragment_output_format == 0x9 &&
         rgba_srgb.swizzle == 0x688 && rgba_srgb.sampled &&
         rgba_srgb.color &&
         bgra.swizzle == 0x60a &&
         bgra.fragment_output_format == 0x99 &&
         bgrx.swizzle == 0xa0a &&
         bgrx.fragment_output_format == 0x99 && alpha.sampled &&
         alpha.image_data_format == LG200_IMAGE_DATA_FORMAT_R8 &&
         r8.hardware_format == LG200_COLOR_HARDWARE_FORMAT_R8 &&
         r8.swizzle == 0xb20 && r8.fragment_output_format == 0x9 &&
         r8.color && r8.sampled &&
         rg8.hardware_format == LG200_COLOR_HARDWARE_FORMAT_RG8 &&
         rg8.swizzle == 0xb08 && rg8.fragment_output_format == 0x9 &&
         rg8.color && rg8.sampled &&
         r16f.hardware_format ==
            LG200_COLOR_HARDWARE_FORMAT_R16_FLOAT &&
         r16f.image_data_format == LG200_IMAGE_DATA_FORMAT_R16 &&
         r16f.image_number_format == LG200_IMAGE_NUMBER_FORMAT_FLOAT &&
         r16f.swizzle == 0xb20 && r16f.fragment_output_format == 0x9 &&
         r16f.sampled && r16f.color &&
         /* A 16-bit float attachment must export the packed FLOAT16 pair:
          * a FLOAT32/4 tuple stores the raw f32 words (read back as their
          * half pairs) and spills three surplus words into the following
          * pixels. */
         r16f.fragment_export_format == LCO_FRAGMENT_EXPORT_FLOAT16 &&
         r16f.fragment_export_channels == 2 &&
         rg16f.hardware_format ==
            LG200_COLOR_HARDWARE_FORMAT_RG16_FLOAT &&
         rg16f.image_data_format == LG200_IMAGE_DATA_FORMAT_RG16 &&
         rg16f.image_number_format == LG200_IMAGE_NUMBER_FORMAT_FLOAT &&
         rg16f.swizzle == 0xb08 && rg16f.fragment_output_format == 0x9 &&
         rg16f.sampled && rg16f.color &&
         rg16f.fragment_export_format == LCO_FRAGMENT_EXPORT_FLOAT16 &&
         rg16f.fragment_export_channels == 2 &&
         rgba16f.hardware_format ==
            LG200_COLOR_HARDWARE_FORMAT_RGBA16_FLOAT &&
         rgba16f.image_data_format == LG200_IMAGE_DATA_FORMAT_RGBA16 &&
         rgba16f.image_number_format == LG200_IMAGE_NUMBER_FORMAT_FLOAT &&
         rgba16f.swizzle == 0x688 &&
         rgba16f.fragment_output_format == 0x9 &&
         rgba16f.sampled && rgba16f.color &&
         rgba16f.fragment_export_format == LCO_FRAGMENT_EXPORT_FLOAT16 &&
         rgba16f.fragment_export_channels == 2 &&
         r32f.hardware_format ==
            LG200_COLOR_HARDWARE_FORMAT_R32_FLOAT &&
         r32f.image_data_format == LG200_IMAGE_DATA_FORMAT_R32 &&
         r32f.image_number_format == LG200_IMAGE_NUMBER_FORMAT_FLOAT &&
         r32f.swizzle == 0xb20 && r32f.fragment_output_format == 0x1 &&
         r32f.sampled && r32f.color &&
         /* One 32-bit word per 32-bit pixel component: exporting four
          * channels into an R32F surface writes the surplus components
          * into the next three pixels. */
         r32f.fragment_export_format == LCO_FRAGMENT_EXPORT_FLOAT32 &&
         r32f.fragment_export_channels == 1 &&
         rg32f.hardware_format ==
            LG200_COLOR_HARDWARE_FORMAT_RG32_FLOAT &&
         rg32f.image_data_format == LG200_IMAGE_DATA_FORMAT_RG32 &&
         rg32f.image_number_format == LG200_IMAGE_NUMBER_FORMAT_FLOAT &&
         rg32f.swizzle == 0xb08 && rg32f.fragment_output_format == 0x5 &&
         rg32f.sampled && rg32f.color &&
         rg32f.fragment_export_format == LCO_FRAGMENT_EXPORT_FLOAT32 &&
         rg32f.fragment_export_channels == 2 &&
         rgba32f.hardware_format ==
            LG200_COLOR_HARDWARE_FORMAT_RGBA32_FLOAT &&
         rgba32f.image_data_format == LG200_IMAGE_DATA_FORMAT_RGBA32 &&
         rgba32f.image_number_format == LG200_IMAGE_NUMBER_FORMAT_FLOAT &&
         rgba32f.swizzle == 0x688 &&
         rgba32f.fragment_output_format == 0xb &&
         rgba32f.sampled && rgba32f.color &&
         rgba32f.fragment_export_format == LCO_FRAGMENT_EXPORT_FLOAT32 &&
         rgba32f.fragment_export_channels == 4 &&
         r11g11b10f.hardware_format ==
            LG200_COLOR_HARDWARE_FORMAT_R11G11B10_FLOAT &&
         r11g11b10f.image_data_format ==
            LG200_IMAGE_DATA_FORMAT_R11G11B10 &&
         r11g11b10f.image_number_format ==
            LG200_IMAGE_NUMBER_FORMAT_FLOAT &&
         r11g11b10f.swizzle == 0xa88 &&
         /* The SIO1 format nibble must match the export tuple.  With the
          * 0x9 slot (the half-float pair slot the 16-bit carriers use) the
          * four FLOAT32 channels of an R11F attachment are stored as
          * something the surface never decodes back - a draw of
          * (0.125,0.25,0.5,1) into that FBO reads back (0,1.5,0,1) - while
          * 0xb, the nibble RGBA32F uses for the same FLOAT32/4 export,
          * round-trips exactly. */
         r11g11b10f.fragment_output_format == 0xb &&
         r11g11b10f.sampled && r11g11b10f.color &&
         r11g11b10f.fragment_export_format ==
            LCO_FRAGMENT_EXPORT_FLOAT32 &&
         r11g11b10f.fragment_export_channels == 4 &&
         rgb10a2.hardware_format ==
            LG200_COLOR_HARDWARE_FORMAT_RGB10A2 &&
         rgb10a2.image_data_format == LG200_IMAGE_DATA_FORMAT_RGB10A2 &&
         rgb10a2.image_number_format == LG200_IMAGE_NUMBER_FORMAT_UNORM &&
         rgb10a2.swizzle == 0x688 &&
         rgb10a2.fragment_output_format == 0xa &&
         rgb10a2.fragment_export_format == LCO_FRAGMENT_EXPORT_RGB10A2 &&
         rgb10a2.fragment_export_channels == 2 && rgb10a2.sampled &&
         rgb10a2.color,
      "color, sRGB, and sampled float formats retain their captured mappings");
static const struct {
   enum pipe_format format;
   uint8_t data_format;
   uint8_t number_format;
   uint16_t swizzle;
   uint8_t hardware_format;
   uint8_t mrt_format;
   enum lco_fragment_export_format export_format;
   uint8_t export_channels;
} integer_formats[] = {
   {PIPE_FORMAT_R8_UINT, LG200_IMAGE_DATA_FORMAT_R8,
    LG200_IMAGE_NUMBER_FORMAT_UINT, 0xb20,
    LG200_COLOR_HARDWARE_FORMAT_R8_UINT, 0x8,
    LCO_FRAGMENT_EXPORT_UINT8, 1},
   {PIPE_FORMAT_R8_SINT, LG200_IMAGE_DATA_FORMAT_R8,
    LG200_IMAGE_NUMBER_FORMAT_SINT, 0xb20,
    LG200_COLOR_HARDWARE_FORMAT_R8_SINT, 0x8,
    LCO_FRAGMENT_EXPORT_SINT8, 1},
   {PIPE_FORMAT_R8G8_UINT, LG200_IMAGE_DATA_FORMAT_RG8,
    LG200_IMAGE_NUMBER_FORMAT_UINT, 0xb08,
    LG200_COLOR_HARDWARE_FORMAT_RG8_UINT, 0x8,
    LCO_FRAGMENT_EXPORT_UINT8, 1},
   {PIPE_FORMAT_R8G8_SINT, LG200_IMAGE_DATA_FORMAT_RG8,
    LG200_IMAGE_NUMBER_FORMAT_SINT, 0xb08,
    LG200_COLOR_HARDWARE_FORMAT_RG8_SINT, 0x8,
    LCO_FRAGMENT_EXPORT_SINT8, 1},
   {PIPE_FORMAT_R8G8B8A8_UINT, LG200_IMAGE_DATA_FORMAT_RGBA8,
    LG200_IMAGE_NUMBER_FORMAT_UINT, 0x688,
    LG200_COLOR_HARDWARE_FORMAT_RGBA8_UINT, 0x8,
    LCO_FRAGMENT_EXPORT_UINT8, 1},
   {PIPE_FORMAT_R8G8B8A8_SINT, LG200_IMAGE_DATA_FORMAT_RGBA8,
    LG200_IMAGE_NUMBER_FORMAT_SINT, 0x688,
    LG200_COLOR_HARDWARE_FORMAT_RGBA8_SINT, 0x8,
    LCO_FRAGMENT_EXPORT_SINT8, 1},
   {PIPE_FORMAT_R16_UINT, LG200_IMAGE_DATA_FORMAT_R16,
    LG200_IMAGE_NUMBER_FORMAT_UINT, 0xb20,
    LG200_COLOR_HARDWARE_FORMAT_R16_UINT, 0xa,
    LCO_FRAGMENT_EXPORT_UINT16, 2},
   {PIPE_FORMAT_R16_SINT, LG200_IMAGE_DATA_FORMAT_R16,
    LG200_IMAGE_NUMBER_FORMAT_SINT, 0xb20,
    LG200_COLOR_HARDWARE_FORMAT_R16_SINT, 0xa,
    LCO_FRAGMENT_EXPORT_SINT16, 2},
   {PIPE_FORMAT_R16G16_UINT, LG200_IMAGE_DATA_FORMAT_RG16,
    LG200_IMAGE_NUMBER_FORMAT_UINT, 0xb08,
    LG200_COLOR_HARDWARE_FORMAT_RG16_UINT, 0xa,
    LCO_FRAGMENT_EXPORT_UINT16, 2},
   {PIPE_FORMAT_R16G16_SINT, LG200_IMAGE_DATA_FORMAT_RG16,
    LG200_IMAGE_NUMBER_FORMAT_SINT, 0xb08,
    LG200_COLOR_HARDWARE_FORMAT_RG16_SINT, 0xa,
    LCO_FRAGMENT_EXPORT_SINT16, 2},
   {PIPE_FORMAT_R16G16B16A16_UINT, LG200_IMAGE_DATA_FORMAT_RGBA16,
    LG200_IMAGE_NUMBER_FORMAT_UINT, 0x688,
    LG200_COLOR_HARDWARE_FORMAT_RGBA16_UINT, 0xa,
    LCO_FRAGMENT_EXPORT_UINT16, 2},
   {PIPE_FORMAT_R16G16B16A16_SINT, LG200_IMAGE_DATA_FORMAT_RGBA16,
    LG200_IMAGE_NUMBER_FORMAT_SINT, 0x688,
    LG200_COLOR_HARDWARE_FORMAT_RGBA16_SINT, 0xa,
    LCO_FRAGMENT_EXPORT_SINT16, 2},
   {PIPE_FORMAT_R32_UINT, LG200_IMAGE_DATA_FORMAT_R32,
    LG200_IMAGE_NUMBER_FORMAT_UINT, 0xb20,
    LG200_COLOR_HARDWARE_FORMAT_R32_UINT, 0x2,
    LCO_FRAGMENT_EXPORT_UINT32, 1},
   {PIPE_FORMAT_R32_SINT, LG200_IMAGE_DATA_FORMAT_R32,
    LG200_IMAGE_NUMBER_FORMAT_SINT, 0xb20,
    LG200_COLOR_HARDWARE_FORMAT_R32_SINT, 0x2,
    LCO_FRAGMENT_EXPORT_SINT32, 1},
   {PIPE_FORMAT_R32G32_UINT, LG200_IMAGE_DATA_FORMAT_RG32,
    LG200_IMAGE_NUMBER_FORMAT_UINT, 0xb08,
    LG200_COLOR_HARDWARE_FORMAT_RG32_UINT, 0x7,
    LCO_FRAGMENT_EXPORT_UINT32, 2},
   {PIPE_FORMAT_R32G32_SINT, LG200_IMAGE_DATA_FORMAT_RG32,
    LG200_IMAGE_NUMBER_FORMAT_SINT, 0xb08,
    LG200_COLOR_HARDWARE_FORMAT_RG32_SINT, 0x7,
    LCO_FRAGMENT_EXPORT_SINT32, 2},
   {PIPE_FORMAT_R32G32B32A32_UINT, LG200_IMAGE_DATA_FORMAT_RGBA32,
    LG200_IMAGE_NUMBER_FORMAT_UINT, 0x688,
    LG200_COLOR_HARDWARE_FORMAT_RGBA32_UINT, 0xc,
    LCO_FRAGMENT_EXPORT_UINT32, 4},
   {PIPE_FORMAT_R32G32B32A32_SINT, LG200_IMAGE_DATA_FORMAT_RGBA32,
    LG200_IMAGE_NUMBER_FORMAT_SINT, 0x688,
    LG200_COLOR_HARDWARE_FORMAT_RGBA32_SINT, 0xc,
    LCO_FRAGMENT_EXPORT_SINT32, 4},
};
for (unsigned i = 0; i < ARRAY_SIZE(integer_formats); ++i) {
   struct loong_format_info integer = {0};
   CHECK(loong_resource_get_format_info(integer_formats[i].format,
                                        &integer) &&
            integer.image_data_format == integer_formats[i].data_format &&
            integer.image_number_format ==
               integer_formats[i].number_format &&
            integer.swizzle == integer_formats[i].swizzle &&
            integer.hardware_format == integer_formats[i].hardware_format &&
            integer.fragment_output_format == integer_formats[i].mrt_format &&
            integer.fragment_export_format == integer_formats[i].export_format &&
            integer.fragment_export_channels ==
               integer_formats[i].export_channels &&
            integer.sampled && integer.color && !integer.depth,
         "integer format retains its captured image, RT, and export mapping");
}
CHECK(screen->is_format_supported(screen, PIPE_FORMAT_R8G8B8A8_UNORM,
                                  PIPE_TEXTURE_2D, 1, 1,
                                  PIPE_BIND_RENDER_TARGET |
                                  PIPE_BIND_BLENDABLE),
      "screen exposes the bounded blendable render-target format");
CHECK(screen->is_format_supported(screen, PIPE_FORMAT_R10G10B10A2_UNORM,
                                  PIPE_TEXTURE_2D, 1, 1,
                                  PIPE_BIND_RENDER_TARGET |
                                  PIPE_BIND_BLENDABLE),
      "screen exposes native RGB10A2 rendering and standard blending");
 CHECK(screen->is_format_supported(screen, PIPE_FORMAT_R8G8B8A8_UNORM,
                                   PIPE_TEXTURE_2D, 1, 1,
                                   PIPE_BIND_SAMPLER_VIEW) &&
          screen->is_format_supported(
             screen, PIPE_FORMAT_R8G8B8A8_SRGB, PIPE_TEXTURE_2D, 1, 1,
             PIPE_BIND_SAMPLER_VIEW) &&
          screen->is_format_supported(
             screen, PIPE_FORMAT_B8G8R8A8_UNORM, PIPE_TEXTURE_2D, 1, 1,
             PIPE_BIND_SAMPLER_VIEW),
       "screen exposes linear and sRGB RGBA8 sampled-image formats");
CHECK(screen->is_format_supported(
         screen, PIPE_FORMAT_R8G8B8A8_SRGB, PIPE_TEXTURE_2D, 1, 1,
         PIPE_BIND_RENDER_TARGET),
      "sRGB attachments expose the reviewed render-target binding");
CHECK(screen->is_format_supported(
         screen, PIPE_FORMAT_R16G16B16A16_FLOAT, PIPE_TEXTURE_2D, 1, 1,
         PIPE_BIND_SAMPLER_VIEW),
      "RGBA16F sampled-image format is supported");
CHECK(screen->is_format_supported(
         screen, PIPE_FORMAT_R32G32B32A32_FLOAT, PIPE_TEXTURE_2D, 1, 1,
         PIPE_BIND_SAMPLER_VIEW),
      "RGBA32F sampled-image format is supported");
CHECK(screen->is_format_supported(
         screen, PIPE_FORMAT_R11G11B10_FLOAT, PIPE_TEXTURE_2D, 1, 1,
         PIPE_BIND_SAMPLER_VIEW),
      "R11G11B10F sampled-image format is supported");
CHECK(screen->is_format_supported(
         screen, PIPE_FORMAT_R32G32B32A32_UINT, PIPE_TEXTURE_2D, 1, 1,
         PIPE_BIND_SAMPLER_VIEW) &&
         screen->is_format_supported(
            screen, PIPE_FORMAT_R32G32B32A32_SINT, PIPE_TEXTURE_1D, 1, 1,
            PIPE_BIND_SAMPLER_VIEW) &&
         screen->is_format_supported(
            screen, PIPE_FORMAT_R32G32B32A32_UINT, PIPE_TEXTURE_1D_ARRAY,
            1, 1, PIPE_BIND_SAMPLER_VIEW) &&
         screen->is_format_supported(
            screen, PIPE_FORMAT_R32G32B32A32_SINT, PIPE_TEXTURE_2D_ARRAY,
            1, 1, PIPE_BIND_SAMPLER_VIEW) &&
         screen->is_format_supported(
            screen, PIPE_FORMAT_R32G32B32A32_UINT, PIPE_TEXTURE_3D, 1, 1,
            PIPE_BIND_SAMPLER_VIEW) &&
         /* The 3D target is on the integer render-target whitelist like the
          * 2D-array one: the template's 3D arm accepts every sampled colour
          * carrier (format.sampled && format.color), so glTexImage3D with an
          * explicit integer internal format creates the resource and st
          * reports the framebuffer complete.  Without the whitelist entry
          * every draw into it is rejected with "framebuffer is outside the
          * supported draw contract", although CTS functional.fbo.color.tex3d.*
          * renders and reads back all integer formats, and the 3D layer rides
          * the same tile-2 layout as the non-integer 3D render targets. */
         screen->is_format_supported(
            screen, PIPE_FORMAT_R32G32B32A32_UINT, PIPE_TEXTURE_3D, 1, 1,
            PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW) &&
         screen->is_format_supported(
            screen, PIPE_FORMAT_R32G32B32A32_UINT, PIPE_TEXTURE_2D, 1, 1,
            PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW) &&
         /* CUBE is on the integer sampled-target whitelist with the
          * sampled-format arm: the GL_RGBA32I/32UI rows hold one format each,
          * so excluding cubes leaves them empty and every
          * texturesize-{is,us}amplercube test aborts in
          * _mesa_choose_texture_format.  Integer cubes are creatable and
          * answer textureSize (textureSize fs isamplerCube / usamplerCube);
          * integer cube texelFetch stays refused at the GLSL level. */
         screen->is_format_supported(
            screen, PIPE_FORMAT_R32G32B32A32_SINT, PIPE_TEXTURE_CUBE, 1, 1,
            PIPE_BIND_SAMPLER_VIEW) &&
         /* RECT is on the integer sampled-target whitelist with the
          * isampler2DRect fetch path (loong_integer_sampled_target lists
          * PIPE_TEXTURE_RECT). */
         screen->is_format_supported(
            screen, PIPE_FORMAT_R32G32B32A32_SINT, PIPE_TEXTURE_RECT, 1, 1,
            PIPE_BIND_SAMPLER_VIEW),
      "integer image formats expose the reviewed non-MS fetch targets");
CHECK(screen->is_format_supported(
         screen, PIPE_FORMAT_R8G8B8A8_UINT, PIPE_TEXTURE_2D, 4, 4,
         PIPE_BIND_SAMPLER_VIEW) &&
         screen->is_format_supported(
            screen, PIPE_FORMAT_R16G16_SINT, PIPE_TEXTURE_2D_ARRAY, 4, 4,
            PIPE_BIND_SAMPLER_VIEW) &&
         screen->is_format_supported(
            screen, PIPE_FORMAT_R32_UINT, PIPE_TEXTURE_2D, 4, 4,
            PIPE_BIND_SAMPLER_VIEW) &&
         screen->is_format_supported(
            screen, PIPE_FORMAT_R8_UINT, PIPE_TEXTURE_2D, 4, 4,
            PIPE_BIND_SAMPLER_VIEW) &&
         screen->is_format_supported(
            screen, PIPE_FORMAT_R8G8B8A8_SINT, PIPE_TEXTURE_2D, 4, 4,
            PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW),
      "4x integer sampling exposes every reviewed integer block size and RT path");
CHECK(screen->is_format_supported(
         screen, PIPE_FORMAT_R8G8B8A8_UNORM, PIPE_TEXTURE_1D, 1, 1,
         PIPE_BIND_SAMPLER_VIEW),
      "1D RGBA8 sampling supports the reviewed texel-fetch target");
CHECK(screen->is_format_supported(
         screen, PIPE_FORMAT_R16G16B16A16_FLOAT, PIPE_TEXTURE_2D, 1, 1,
         PIPE_BIND_RENDER_TARGET),
      "RGBA16F render-target format is open");
/* The array arm of loong_image_template_supported carries every sampled
 * colour format of the format info table (plus the integer sampled set and
 * the array depth carrier), and loong_resource_is_format_supported mirrors
 * it.  Stopping at the 8-bit RGBA carriers leaves the single-candidate rows of
 * the format_map (GL_RGBA32F -> PIPE_FORMAT_R32G32B32A32_FLOAT at
 * st_format.c:554, GL_RGBA32I/32UI) with no candidate at all:
 * st_ChooseTextureFormat returns MESA_FORMAT_NONE and
 * _mesa_choose_texture_format aborts on its "f != MESA_FORMAT_NONE" assert
 * (teximage.c:2978).  st always asks for PIPE_BIND_RENDER_TARGET together with
 * a texture (LOONG_DEBUG_FORMAT=1 prints bind=0xa for a plain sampler-only
 * glTexImage2D), so the arm cannot be gated on that binding being absent; a
 * render-target-gated arm reaches creation and every such texture fails with
 * GL_OUT_OF_MEMORY instead.  The formats are texelFetchable - 1D/2D float and
 * integer arrays all work (texelFetch fs sampler1DArray / sampler2DArray /
 * isampler1DArray / isampler2DArray) - so the arm advertises a capability
 * rather than hiding one. */
CHECK(screen->is_format_supported(
         screen, PIPE_FORMAT_R32G32B32A32_FLOAT,
         PIPE_TEXTURE_2D_ARRAY, 1, 1, PIPE_BIND_SAMPLER_VIEW) &&
         screen->is_format_supported(
            screen, PIPE_FORMAT_R32G32B32A32_FLOAT,
            PIPE_TEXTURE_1D_ARRAY, 1, 1,
            PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW) &&
         screen->is_format_supported(
            screen, PIPE_FORMAT_R16G16B16A16_FLOAT,
            PIPE_TEXTURE_2D_ARRAY, 1, 1, PIPE_BIND_SAMPLER_VIEW),
      "RGBA32F/RGBA16F array sampled-image formats are open");
CHECK(screen->is_format_supported(
         screen, PIPE_FORMAT_R32G32B32A32_FLOAT, PIPE_TEXTURE_3D, 1, 1,
         PIPE_BIND_SAMPLER_VIEW),
      "RGBA32F 3D sampled-image format is open");
CHECK(screen->is_format_supported(
         screen, PIPE_FORMAT_R8_UNORM, PIPE_TEXTURE_2D, 1, 1,
         PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW |
         PIPE_BIND_BLENDABLE) &&
         screen->is_format_supported(
            screen, PIPE_FORMAT_R8G8_UNORM, PIPE_TEXTURE_2D, 1, 1,
            PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW |
            PIPE_BIND_BLENDABLE) &&
         !screen->is_format_supported(
            screen, PIPE_FORMAT_R8_UNORM, PIPE_TEXTURE_2D, 1, 1,
            PIPE_BIND_RENDER_TARGET | PIPE_BIND_LINEAR),
      "R8 and RG8 expose only the captured internal tile2 attachment path");
CHECK(screen->is_format_supported(
         screen, PIPE_FORMAT_R8G8B8A8_UNORM, PIPE_TEXTURE_1D_ARRAY, 1, 1,
         PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW) &&
         screen->is_format_supported(
            screen, PIPE_FORMAT_R8G8B8A8_UNORM, PIPE_TEXTURE_2D_ARRAY, 1, 1,
            PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW) &&
         /* The array arm follows the sampled-colour rule, so R8/RG8 layers
          * are creatable too; the export rule is what stays restricted: an
          * array resource is private (no shared handle, no dmabuf), which the
          * PIPE_BIND_SHARED check pins. */
         screen->is_format_supported(
            screen, PIPE_FORMAT_R8_UNORM, PIPE_TEXTURE_2D_ARRAY, 1, 1,
            PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW) &&
         !screen->is_format_supported(
            screen, PIPE_FORMAT_R8G8B8A8_UNORM, PIPE_TEXTURE_2D_ARRAY, 1, 1,
            PIPE_BIND_SHARED),
      "array formats are sampled-colour and stay private resources");
CHECK(screen->is_format_supported(screen, PIPE_FORMAT_R32G32_FLOAT,
                                  PIPE_BUFFER, 1, 1,
                                  PIPE_BIND_VERTEX_BUFFER) &&
         screen->is_format_supported(
            screen, PIPE_FORMAT_R32G32B32A32_FLOAT, PIPE_BUFFER, 1, 1,
            PIPE_BIND_VERTEX_BUFFER) &&
         screen->is_format_supported(
            screen, PIPE_FORMAT_R8G8B8A8_UNORM, PIPE_BUFFER, 1, 1,
            PIPE_BIND_VERTEX_BUFFER) &&
         screen->is_format_supported(
            screen, PIPE_FORMAT_R16G16_SNORM, PIPE_BUFFER, 1, 1,
            PIPE_BIND_VERTEX_BUFFER) &&
         screen->is_format_supported(
            screen, PIPE_FORMAT_R16G16B16A16_FLOAT, PIPE_BUFFER, 1, 1,
            PIPE_BIND_VERTEX_BUFFER),
      "screen exposes captured float, normalized, and half vertex tuples");
CHECK(screen->is_format_supported(
         screen, PIPE_FORMAT_R32G32B32A32_UINT, PIPE_BUFFER, 1, 1,
         PIPE_BIND_SAMPLER_VIEW) &&
         screen->is_format_supported(
            screen, PIPE_FORMAT_R32G32B32A32_SINT, PIPE_BUFFER, 1, 1,
            PIPE_BIND_SAMPLER_VIEW) &&
         !screen->is_format_supported(
            screen, PIPE_FORMAT_R32G32B32A32_UINT, PIPE_BUFFER, 4, 4,
            PIPE_BIND_SAMPLER_VIEW),
      "integer texel buffers expose the reviewed single-sample carrier");
CHECK(screen->is_format_supported(screen, PIPE_FORMAT_B8G8R8X8_UNORM,
                                  PIPE_TEXTURE_RECT, 1, 1,
                                  PIPE_BIND_RENDER_TARGET),
      "screen exposes rectangle render targets for DRI drawables");
CHECK(screen->is_format_supported(
         screen, PIPE_FORMAT_R8G8B8A8_UNORM, PIPE_TEXTURE_RECT, 1, 1,
         PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW |
         PIPE_BIND_BLENDABLE),
      "rectangle textures expose the same RGBA8 sampled attachment path as 2D textures");
CHECK(screen->is_format_supported(screen, PIPE_FORMAT_A8_UNORM,
                                  PIPE_TEXTURE_2D, 1, 1,
                                  PIPE_BIND_SAMPLER_VIEW),
      "screen exposes A8 for the internal polygon-stipple texture");
CHECK(screen->is_format_supported(screen, PIPE_FORMAT_X8Z24_UNORM,
                                  PIPE_TEXTURE_RECT, 1, 1,
                                  PIPE_BIND_DEPTH_STENCIL),
      "screen exposes the bounded DRI depth format");
CHECK(screen->is_format_supported(
         screen, PIPE_FORMAT_X8Z24_UNORM, PIPE_TEXTURE_2D, 1, 1,
         PIPE_BIND_DEPTH_STENCIL | PIPE_BIND_SAMPLER_VIEW) &&
         screen->is_format_supported(
            screen, PIPE_FORMAT_X8Z24_UNORM, PIPE_TEXTURE_2D, 1, 1,
            PIPE_BIND_SAMPLER_VIEW),
      "depth resources expose the captured LG200 sampled descriptor path");
CHECK(screen->is_format_supported(
         screen, PIPE_FORMAT_S8_UINT_Z24_UNORM, PIPE_TEXTURE_2D, 1, 1,
         PIPE_BIND_DEPTH_STENCIL | PIPE_BIND_SAMPLER_VIEW) &&
         screen->is_format_supported(
            screen, PIPE_FORMAT_S8_UINT_Z24_UNORM, PIPE_TEXTURE_2D, 1, 1,
            PIPE_BIND_SAMPLER_VIEW) &&
         !screen->is_format_supported(
            screen, PIPE_FORMAT_Z24_UNORM_S8_UINT, PIPE_TEXTURE_2D, 1, 1,
            PIPE_BIND_DEPTH_STENCIL) &&
         !screen->is_format_supported(
            screen, PIPE_FORMAT_X8Z24_UNORM, PIPE_TEXTURE_2D, 1, 1,
            PIPE_BIND_DEPTH_STENCIL | PIPE_BIND_BLENDABLE),
      "screen exposes only the LG200 high-depth packed stencil format");
CHECK(screen->get_screen_fd(screen) == -1,
      "mock screen has no DRM fd");

mock->fail_cs_create = true;
CHECK(screen->context_create(screen, NULL, 0) == NULL &&
         mock->cs_creates == 0,
      "CS context creation failure rolls back Gallium context");
mock->fail_cs_create = false;


   /* The block's last check creates a context to prove the rollback; the env
    * already owns one, so a successful creation here is destroyed again. */
}

int
main(void)
{
   /* No context before the screen contract checks: one check is that a
    * failing CS-context creation leaves the mock's cs_creates at zero, which
    * only holds when the process has not created one already. */
   struct mock_winsys mock;
   mock_winsys_init(&mock);
   struct pipe_screen *screen = loong_screen_create(&mock.base);
   CHECK(screen != NULL, "create screen through an abstract winsys");
   if (!screen)
      return 1;

   test_screen_contract(&mock, screen);

   screen->destroy(screen);
   /* Reset queries advance the mock kernel epoch. Isolate this classification
    * test so no later draw inherits a deliberately injected reset. */
   {
      struct mock_winsys reset_mock;
      mock_winsys_init(&reset_mock);
      struct pipe_screen *reset_screen = loong_screen_create(&reset_mock.base);
      struct pipe_context *reset_ctx = reset_screen
         ? reset_screen->context_create(reset_screen, NULL, 0) : NULL;
      CHECK(reset_ctx != NULL, "create isolated reset-classification context");
      CHECK(reset_screen && reset_screen->caps.device_reset_status_query &&
            !reset_screen->caps.query_timestamp && !reset_screen->caps.query_timestamp_bits,
            "screen advertises reset support but no absent timestamp callback");
      if (reset_ctx) {
         const enum pipe_reset_status reset_expected[] = {
            PIPE_NO_RESET, PIPE_GUILTY_CONTEXT_RESET,
            PIPE_INNOCENT_CONTEXT_RESET, PIPE_UNKNOWN_CONTEXT_RESET,
         };
         for (unsigned i = 0; i < ARRAY_SIZE(reset_expected); ++i) {
            reset_mock.reset_state = i;
            CHECK(reset_ctx->get_device_reset_status(reset_ctx) == reset_expected[i],
                  "frontend reset classification preserves the reported state");
         }
         reset_mock.reset_state = UINT32_MAX;
         CHECK(reset_ctx->get_device_reset_status(reset_ctx) == PIPE_UNKNOWN_CONTEXT_RESET,
               "unrecognized reset state cannot claim an unaffected context");
         reset_mock.reset_state = LOONG_RESET_NONE;
         reset_mock.fail_reset_query = true;
         CHECK(reset_ctx->get_device_reset_status(reset_ctx) == PIPE_UNKNOWN_CONTEXT_RESET,
               "failed reset query preserves uncertainty");
         reset_mock.fail_reset_query = false;
         reset_ctx->destroy(reset_ctx);
      }
      if (reset_screen)
         reset_screen->destroy(reset_screen);
   }
   if (loong_test_failures) {
      fprintf(stderr, "%u loong screen checks failed\n", loong_test_failures);
      return 1;
   }
   printf("loong screen checks passed\n");
   return 0;
}
