/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "loong_screen.h"

#include "loong_context.h"
#include "loong_debug.h"
#include "loong_descriptor.h"
#include "loong_fence.h"
#include "loong_query.h"
#include "loong_resource.h"
#include "lco_compile.h"
#include "compiler/glsl_types.h"
#include "util/disk_cache.h"
#include "util/u_debug.h"
#include "util/u_memory.h"
#include "util/u_screen.h"

#include <stdlib.h>
#include <string.h>

/* The VA-0 page: 32 KiB, the size of one shader-bin page, so an instruction
 * fetch that starts at 0 and walks forward stays inside it for a while instead
 * of faulting again at the next page. */
#define LOONG_ZERO_PAGE_SIZE 0x8000

/* LOONG_ZERO_PAGE: map a page at VA 0 in this screen's VM.
 *
 * The kernel keeps the bottom of the GPU address space unmapped on purpose
 * (loonggpu.va_reserved_kb, 1 MiB), because a client VM that maps VA 0 turns a
 * real null-pointer access into a silent read of whatever the page holds.
 * Mapping it here separates the two readings of a fault at "addr 0x0": an
 * access at address 0, which this page absorbs, or the hardware reporting 0 for
 * a cause that is not an address, in which case the faults continue unchanged.
 *
 * LOONG_ZERO_PAGE_FILL picks the contents (0 = zeros, 1 = 0xff); an instruction
 * fetch walks through the pattern, so a fault that moves to 4, 8 ... or 0x8000
 * says so outright.
 *
 * Never fails the screen: a kernel that refuses VA 0 (the default) prints one
 * line and the run proceeds without the page. */
static void
loong_screen_map_zero_page(struct loong_screen *screen)
{
   struct loong_winsys *ws = screen->ws;
   const struct loong_winsys_info *info = ws->get_info(ws);
   const unsigned fill = (unsigned)debug_get_num_option("LOONG_ZERO_PAGE_FILL", 0);
   void *map = NULL;

   if (ws->bo_create(ws, LOONG_ZERO_PAGE_SIZE, info->min_alignment,
                     LOONG_BO_DOMAIN_GTT, LOONG_BO_CPU_ACCESS,
                     &screen->zero_page_bo)) {
      fprintf(stderr, "loong: VA-0 probe page: bo_create failed\n");
      return;
   }
   if (ws->bo_map(screen->zero_page_bo, &map) || !map) {
      if (map)
         ws->bo_unmap(screen->zero_page_bo);
      fprintf(stderr, "loong: VA-0 probe page: bo_map failed\n");
      goto fail_bo;
   }
   memset(map, fill ? 0xff : 0x00, LOONG_ZERO_PAGE_SIZE);
   ws->bo_unmap(screen->zero_page_bo);

   if (ws->va_alloc_fixed(ws, LOONG_ZERO_PAGE_SIZE, info->min_alignment, 0,
                          &screen->zero_page_va)) {
      fprintf(stderr,
              "loong: VA-0 probe page: the VA range manager refused address 0 "
              "(set loonggpu.va_reserved_kb=0 to allow it)\n");
      goto fail_bo;
   }
   if (ws->bo_va_map(screen->zero_page_bo, 0, LOONG_ZERO_PAGE_SIZE,
                     screen->zero_page_va,
                     LOONG_VA_READ | LOONG_VA_WRITE | LOONG_VA_EXECUTE)) {
      fprintf(stderr,
              "loong: VA-0 probe page: the kernel refused the mapping at 0 "
              "(loonggpu.va_reserved_kb=0 is needed)\n");
      ws->va_free(screen->zero_page_va);
      screen->zero_page_va = NULL;
      goto fail_bo;
   }
   /* va_alloc_fixed() returns error unless it got the address it was asked
    * for, so success is "mapped at 0". */
   fprintf(stderr, "loong: VA-0 probe page mapped at 0x0, %u bytes of %s\n",
           (unsigned)LOONG_ZERO_PAGE_SIZE, fill ? "0xff" : "zeros");
   return;

fail_bo:
   ws->bo_destroy(screen->zero_page_bo);
   screen->zero_page_bo = NULL;
}

static bool
loong_screen_init_border_table(struct loong_screen *screen)
{
   struct loong_winsys *ws = screen->ws;
   const struct loong_winsys_info *info = ws->get_info(ws);

   /* Every winsys created from one DRM file shares a kernel VM (see
    * loong_drm_winsys_create: it dups the caller's fd), and a VM holds at
    * most one mapping of a fixed address, while the texture unit only
    * accepts the border-colour table at LOONG_BORDER_TABLE_ADDRESS (the
    * 0xa1 registration preamble carries that constant).  Take the per-VM
    * shared table when the winsys offers one: only the creator initialises
    * its contents and only the last user tears it down, so a second screen
    * on the same VM gets a usable border table instead of having its MAP
    * rejected and loong_screen_create() returning NULL.  The unit-test mock
    * leaves fixed_bo_get NULL and keeps the private path below. */
   if (ws->fixed_bo_get) {
      bool created = false;
      simple_mtx_t *shared_lock = NULL;
      if (ws->fixed_bo_get(ws, LOONG_BORDER_TABLE_ADDRESS,
                           LOONG_BORDER_TABLE_SIZE, info->min_alignment,
                           &screen->border_color_bo, &screen->border_color_va,
                           &shared_lock, &created))
         return false;
      screen->border_color_shared = true;
      /* Mutate the shared table under the lock it owns, not under this
       * screen's private one: every screen on this VM takes the same lock. */
      if (shared_lock)
         screen->border_color_lock = shared_lock;
      return true;
   }

   int ret = ws->bo_create(ws, LOONG_BORDER_TABLE_SIZE, info->min_alignment,
                           LOONG_BO_DOMAIN_GTT, LOONG_BO_CPU_ACCESS,
                           &screen->border_color_bo);
   if (ret)
      return false;

   void *map = NULL;
   ret = ws->bo_map(screen->border_color_bo, &map);
   if (ret || !map) {
      if (!ret)
         ws->bo_unmap(screen->border_color_bo);
      goto fail_bo;
   }
   memset(map, 0, LOONG_BORDER_TABLE_SIZE);
   ret = ws->bo_unmap(screen->border_color_bo);
   if (ret)
      goto fail_bo;

   ret = ws->va_alloc_fixed(ws, LOONG_BORDER_TABLE_SIZE, info->min_alignment,
                            LOONG_BORDER_TABLE_ADDRESS,
                            &screen->border_color_va);
   if (ret)
      goto fail_bo;
   ret = ws->bo_va_map(screen->border_color_bo, 0, LOONG_BORDER_TABLE_SIZE,
                       screen->border_color_va,
                       LOONG_VA_READ | LOONG_VA_WRITE | LOONG_VA_EXECUTE);
   if (ret)
      goto fail_va;
   return true;

fail_va:
   ws->va_free(screen->border_color_va);
   screen->border_color_va = NULL;
fail_bo:
   ws->bo_destroy(screen->border_color_bo);
   screen->border_color_bo = NULL;
   return false;
}

/* The hardware reads the border colour as a texel of the sampled image
 * format, block_size bytes wide, starting at the entry's texel area
 * (entry base + LOONG_BORDER_ENTRY_TEXEL_OFFSET): RGBA16 reads the four bytes
 * at +16 as two unorm16 and RGBA32F reads sixteen bytes from +16.  The float4
 * at +0 is not consulted. */
bool
loong_screen_write_border_entry(struct loong_screen *screen, unsigned entry,
                                const void *bytes, unsigned size)
{
   if (!screen || !screen->border_color_bo || !bytes || !size ||
       size > LOONG_BORDER_ENTRY_TEXEL_BYTES)
      return false;

   void *map = NULL;
   const int map_ret = screen->ws->bo_map(screen->border_color_bo, &map);
   if (map_ret || !map) {
      if (!map_ret)
         screen->ws->bo_unmap(screen->border_color_bo);
      return false;
   }
   /* The hardware indexes the border table in 16-byte texel units: the border
    * texel a descriptor's pointer selects lives at pointer * 16.  For the
    * default pointer (LOONG_BORDER_COLOR_POINTER = 2) that is base + 0x20.  An
    * 8-byte step only works for one entry: with two or more the middle sampler
    * reads the next entry's colour. */
   uint8_t *texel = (uint8_t *)map + (size_t)entry * 16;
   memset(texel, 0, LOONG_BORDER_ENTRY_TEXEL_BYTES);
   memcpy(texel, bytes, size);
   return screen->ws->bo_unmap(screen->border_color_bo) == 0;
}

static void
loong_init_shader_caps(struct pipe_screen *screen)
{
   struct pipe_shader_caps *vs =
      (struct pipe_shader_caps *)&screen->shader_caps[MESA_SHADER_VERTEX];
   struct pipe_shader_caps *gs =
      (struct pipe_shader_caps *)&screen->shader_caps[MESA_SHADER_GEOMETRY];
   struct pipe_shader_caps *fs =
      (struct pipe_shader_caps *)&screen->shader_caps[MESA_SHADER_FRAGMENT];

   /* st derives glGetShaderPrecisionFormat's integer range from this flag
    * (st_extensions.c: only an "integers" stage reports 31/30 bits, otherwise
    * highp int stays at the 15-bit GL 2.1 default).  The compiler handles
    * 32-bit integer arithmetic, so the declaration belongs here. */
   vs->integers = true;
   vs->max_instructions = 256;
   vs->max_alu_instructions = 256;
   vs->max_inputs = 16;
   vs->max_outputs = 32;
   vs->max_const_buffers = LOONG_MAX_CONSTANT_BUFFERS;
   vs->max_const_buffer0_size = LOONG_MAX_VS_CONSTANT_DATA;
   vs->indirect_const_addr = true;
   vs->max_texture_samplers = LOONG_MAX_TEXTURE_SAMPLERS;
   vs->max_sampler_views = LOONG_MAX_TEXTURE_SAMPLERS;
   vs->max_shader_buffers = LOONG_MAX_SHADER_BUFFERS;
   vs->max_temps = 256;
   vs->supported_irs = 1 << PIPE_SHADER_IR_NIR;

   gs->integers = true;
   gs->max_instructions = 256;
   gs->max_alu_instructions = 256;
   gs->max_inputs = 32;
   gs->max_outputs = 32;
   gs->max_const_buffers = LOONG_MAX_CONSTANT_BUFFERS;
   /* The GS constant window is LOONG_MAX_GS_CONSTANT_DATA bytes, smaller than
    * the VS/FS window.  Advertising the VS limit let an application bind a GS
    * constant buffer the packer then refused (constant_data_size stays 0 and
    * the stage reads a 16-byte descriptor over a window that was never
    * rewritten), so the caps name the window the GS actually has. */
   gs->max_const_buffer0_size = LOONG_MAX_GS_CONSTANT_DATA;
   gs->indirect_const_addr = true;
   gs->max_texture_samplers = LOONG_MAX_TEXTURE_SAMPLERS;
   gs->max_sampler_views = LOONG_MAX_TEXTURE_SAMPLERS;
   gs->max_shader_buffers = LOONG_MAX_SHADER_BUFFERS;
   gs->max_temps = 256;
   gs->supported_irs = 1 << PIPE_SHADER_IR_NIR;

   fs->integers = true;
   fs->max_instructions = 128;
   fs->max_alu_instructions = 128;
   /* The ARB_fragment_program frontend reports and enforces the four
    * GL_MAX_PROGRAM_*_ARB limits from these fields.  Leaving the texture ones
    * at zero made it compute a negative indirection count and then fail.  A
    * dependent texture read is an ordinary instruction here, so the
    * instruction budget is the honest bound. */
   fs->max_tex_instructions = fs->max_instructions;
   fs->max_tex_indirections = fs->max_instructions;
   fs->max_inputs = 32;
   fs->max_outputs = 8;
   fs->max_texture_samplers = LOONG_MAX_TEXTURE_SAMPLERS;
   fs->max_sampler_views = LOONG_MAX_TEXTURE_SAMPLERS;
   fs->max_shader_buffers = LOONG_MAX_SHADER_BUFFERS;
   /* Atomic counters lower to the same fragment SSBO carrier; there is no
    * separate hardware-counter namespace in this driver. */
   fs->max_hw_atomic_counters = 0;
   fs->max_hw_atomic_counter_buffers = 0;
   fs->max_const_buffers = LOONG_MAX_CONSTANT_BUFFERS;
   fs->max_const_buffer0_size = LOONG_MAX_FS_CONSTANT_DATA;
   fs->indirect_const_addr = true;
   fs->max_temps = 256;
   fs->supported_irs = 1 << PIPE_SHADER_IR_NIR;
}

static void
loong_init_screen_caps(struct pipe_screen *screen)
{
   loong_init_shader_caps(screen);
   u_init_pipe_screen_caps(screen, 1);

   struct pipe_caps *caps = (struct pipe_caps *)&screen->caps;
   /* The kernel reports per-context reset status and the winsys forwards it
    * (loong_get_device_reset_status), so a robust context request can be
    * honoured.  Without this flag the DRI frontend refuses
    * GLX_CONTEXT_RESET_NOTIFICATION_STRATEGY_ARB (dri_context.c). */
   caps->device_reset_status_query = true;
   caps->max_render_targets = 8;
   /* Dual-source index-1 output is exported as the next SIO1 render-target
    * slot with the blend-control dual bit set. */
   caps->max_dual_source_render_targets = 1;
   caps->max_texture_2d_size = 8192;
   /* UBO descriptors point at bound buffer BOs; 16 KiB meets the GL 3.1
    * minimum uniform block size. */
   caps->max_constant_buffer_size = 16384;
   caps->constant_buffer_offset_alignment = 16;
   /* GL 3.2 pieces backed by the LG200 depth control and the 4x resource
    * paths. */
   caps->depth_clip_disable = true;
   caps->depth_clip_disable_separate = true;
   /* LG200 has no per-fragment front/back colour select: a fragment reads one
    * varying slot.  Advertising two_sided_color makes the state tracker skip
    * nir_lower_two_sided_color, so every back-facing fragment keeps the front
    * colour.  Clearing it makes st lower the select into the fragment shader,
    * where it reads the FACE varying the compiler delivers. */
   caps->two_sided_color = false;
   /* Quads do follow the provoking-vertex convention: the quad and quad-strip
    * index splits in loong_draw.c head or tail both triangles of each quad with
    * the requested provoking vertex (and the rasterizer's flat-shade selector
    * picks the head).  The cap has to say so: with it false the frontend draws
    * its last-vertex tables while the splits still honour the convention, so
    * every quad reports the first vertex's colour. */
   caps->quads_follow_provoking_vertex_convention = true;
   caps->seamless_cube_map = true;
   caps->texture_multisample = true;
   /* The driver owns mipmap generation for the carriers the generic paths
    * cannot fill: depth/stencil (util_gen_mipmap needs PIPE_MASK_Z blits that
    * the blitter refuses) and packed colour such as RGB9_E5, which the state
    * tracker's _mesa_generate_mipmap fallback leaves black or rejects with
    * GL_OUT_OF_MEMORY.  Without this cap the state tracker never asks the
    * driver - st_gen_mipmap.c short-circuits on it - so those CPU paths stay
    * unreachable.  Every format the driver cannot generate still returns false,
    * and the state tracker falls back as before. */
   caps->generate_mipmap = true;
   /* Float and half-float textures filter linearly on the LG200 sampler.
    * Leaving these false makes st_context.c set ForceFloat32TexNearest, which
    * forces every float/half-float sampler to NEAREST regardless of the
    * application request, and keeps OES_texture_half_float_linear off - the one
    * missing extension that stopped compute_version_es2() from reaching ES 3.0
    * (version.c).  NEAREST and LINEAR read distinct values, so the two filters
    * are genuinely distinct on this sampler. */
   caps->texture_float_linear = true;
   caps->texture_half_float_linear = true;
   /* Sampler views already compose texture and view swizzles through the
    * LG200 image descriptor destination-select fields. */
   caps->texture_swizzle = true;
   /* Primitive restart is split CPU-side in the driver: keep every mode
    * marked restart-capable so the state tracker hands the restart flag
    * and the (possibly custom) index through instead of converting the
    * strip cuts into one restart-free strip. */
   caps->primitive_restart = true;
   caps->primitive_restart_fixed_index = true;
   caps->emulate_nonfixed_primitive_restart = false;
   /* GL 3.0 minimums: 3D 256 and cube 2048.  GL_MAX_CUBE_MAP_TEXTURE_SIZE
    * must reach 2048, so the cube needs 12 levels; the cube template accepts
    * 2048 faces (each face is a plain 2D image), so the advertised limit is
    * backed by creation.  Array descriptors and nonzero layers are captured
    * for both supported array targets. */
   caps->max_texture_3d_levels = 9;
   caps->max_texture_cube_levels = 12;
   caps->max_texture_array_layers = 256;
   caps->max_vertex_buffers = LOONG_MAX_VERTEX_BUFFERS;
   caps->shader_buffer_offset_alignment = 4;
   /* LG200 descriptors carry a full 32-bit byte range, but this value is what
    * the GL layer reports *and* enforces: advertising UINT32_MAX made
    * GL_MAX_SHADER_STORAGE_BLOCK_SIZE report INT_MAX while the GLSL linker
    * compared the block size against UINT32_MAX, so a block one element past
    * the reported maximum still linked - and the over-sized block then
    * allocated and mapped the reported 2 GB buffer.
    *
    * 1 GiB is 8x the ARB_shader_storage_buffer_object minimum (2^27) and is
    * what this stack serves end to end. */
   caps->max_shader_buffer_size = 1u << 30;
   caps->max_combined_shader_buffers = LOONG_MAX_SHADER_BUFFERS;
   /* Texel (buffer) textures: advertised so ARB_texture_buffer_object opens.
    * The GL frontend lowers samplerBuffer texelFetch; the sampler view binds a
    * PIPE_BUFFER sampled view and the LCO scalar-buffer path reads it. */
   caps->texture_buffer_objects = true;
   caps->max_texel_buffer_elements = 1 << 20;
   caps->texture_buffer_offset_alignment = 16;
   /* The part has a copy engine (XDMA), so a pixel-buffer-object transfer is a
    * strided DMA copy between the buffer and the image rather than the state
    * tracker's fragment-shader draw (pipe_context::image_copy_buffer in
    * loong_transfer.c).  The DMA shape binds no sampler, no render target and
    * no shader. */
   caps->pbo_image_copy = true;
   caps->max_varyings = 32;
   caps->max_geometry_output_vertices = 256;
   caps->max_geometry_total_output_components = 1024;
   /* The streamout kernel addresses the slot-2 descriptor, so one buffer is
    * described first; a second (rw+0x28) needs a multi-target SS kernel.
    * Interleaved and separate component budgets follow the 16-byte record model
    * (stride up to 64 dwords).  The record layout is packed: the st's
    * DisableTransformFeedbackPacking path otherwise lowers subscripted captures
    * (v[0]) through gl_nir_lower_xfb_varying, which asserts on split varying
    * arrays. */
   caps->max_stream_output_buffers = 4;
   caps->max_vertex_streams = 1;
   caps->stream_output_pause_resume = false;
   caps->stream_output_interleave_buffers = false;
   caps->packed_stream_output = true;
   caps->max_stream_output_separate_components = 16;
   caps->max_stream_output_interleaved_components = 64;
   /* The sampled descriptor packs LOD bias in 8-bit signed fixed point, so the
    * GL 2.1 minimum of +/-2.0 is within capability.  The ranges are what the
    * hardware accepts: ALIASED/SMOOTH_LINE_WIDTH_RANGE "0 32",
    * ALIASED/SMOOTH_POINT_SIZE_RANGE "0.125 2048", POINT_SIZE_GRANULARITY
    * 0.125.  A [1, 1] line range left max_line_width at the struct default, so
    * GL_ALIASED_LINE_WIDTH_RANGE read back inverted. */
   caps->min_point_size = 0.125f;
   caps->max_point_size = 2048.0f;
   caps->min_point_size_aa = 0.125f;
   caps->max_point_size_aa = 2048.0f;
   caps->point_size_granularity = 0.125f;
   caps->min_line_width = 0.0f;
   caps->max_line_width = 32.0f;
   caps->min_line_width_aa = 0.0f;
   caps->max_line_width_aa = 32.0f;
   /* GL_MAX_TEXTURE_LOD_BIAS.  The LG200 sampled descriptor stores the bias as
    * fixed point over [-16, 15.996] and the hardware applies it arithmetically,
    * saturating at the bound mip level rather than wrapping: on a 4096->1
    * NEAREST_MIPMAP_NEAREST chain the sampled level equals the bias up to the
    * last level and stays there beyond.  Large and negative bias sums still
    * saturate at the first/last level, so no bias can wrap to a wrong mip.
    * 15.0 stays inside the packable range and matches the crocus/iris/lima/
    * freedreno default; the 2.0 table minimum is not enough for a legal
    * 2.047244 bias, which deqp derives from this value. */
   caps->max_texture_lod_bias = 15.0f;
   /* Anisotropic filtering is NOT advertised.  The LG200 sampler carries a
    * 3-bit log2 ratio and the override enable, but the native encoding is inert
    * on this hardware (samples stay isotropic) and the encoding contract is not
    * established.  Advertising it would promise a filtering quality that cannot
    * take effect, so the cap stays off until the ratio is shown to change the
    * sample pattern.  The sampler packer keeps the encoding for that work. */
   caps->anisotropic_filter = false;
   caps->max_texture_anisotropy = 1.0f;
   caps->native_fence_fd = true;
   caps->blend_equation_separate = true;
   caps->alpha_test = false;
   caps->indep_blend_enable = true;
   caps->indep_blend_func = true;
   /* Occlusion counter (GL_SAMPLES_PASSED): selector 0x400000, 0x0d begin
    * resets the hardware counter, 0x0c samples it into an 8-byte u64 slot.
    *
    * The counter is global: the hardware has one per device and no per-context
    * variant, so concurrent clients inside a bracket add their samples to this
    * result.  Guaranteed: one client's bracket is exact - the begin/end packets
    * bracket its own draws and the query flush waits for the sample fence.  Not
    * guaranteed: another context drawing inside the bracket window.
    *
    * Neither repair is available: a device-level gate held from begin to end
    * would deadlock a single thread that drives two contexts, and retracting
    * the capability turns a legal ES3 GL_ANY_SAMPLES_PASSED into
    * GL_INVALID_ENUM (queryobj.c validates it against
    * EXT_occlusion_query_boolean, which extensions_table.h aliases to this
    * cap). */
   caps->occlusion_query = true;
   /* TIME_ELAPSED via the timestamp packets. */
   caps->query_time_elapsed = true;
   /* GL_TIMESTAMP is the same timestamp-end packet without the begin sample;
    * the 64-bit counter is converted to nanoseconds. */
   caps->query_timestamp = true;
   caps->query_timestamp_bits = 64;
   /* NV_conditional_render: the predicate is evaluated CPU-side, so the query
    * bracket and the predicate draws are submitted separately. */
   caps->conditional_render = true;
   /* Mixed-size and depth-only framebuffer sub-contracts are supported. */
   caps->mixed_framebuffer_sizes = true;
   caps->dithering = false;
   /* The geometry path's clip-distance handling can only be exercised in GL
    * when the front end keeps the clip writes, so LOONG_CLIP_PLANES=N raises
    * the advertisement.  The default is 0: the GL driver never enabled user
    * clip planes, and no GL client carries a clip payload. */
   caps->clip_planes = LOONG_DBG_VALUE(clip_planes, 0);
   caps->generate_mipmap = true;
   caps->npot_textures = true;
   caps->no_msaa_resolve_scaled = true;
   /* The LG200 descriptor has no reviewed native legacy GL_CLAMP mode. */
   caps->gl_clamp = false;
   caps->dest_surface_srgb_control = true;
   caps->vs_instanceid = true;
   /* Instance launches deliver the instance id in the VS instance VGPR
    * (Domain Stage Config Input Instance ID); per-attribute divisors are
    * lowered in the vertex fetch index by the compiler. */
   caps->vertex_element_instance_divisor = true;
   caps->fs_position_is_sysval = true;
   /* The rasterizer emits gl_FragCoord with a TOP-LEFT origin: gl_FragCoord.y
    * reads 0.5 on the GL top row and height - 0.5 on the bottom row, for
    * window and FBO draws alike.  Advertising fs_coord_origin_lower_left made
    * the state tracker believe the hardware already matched GL's lower-left
    * convention, so it inserted no y transform and the shader saw the inverted
    * value.  Advertising the upper-left origin makes nir_lower_wpos_ytransform
    * emit y = height - y (half-integer centres, which the hardware
    * provides). */
   caps->fs_coord_origin_upper_left = true;
   caps->fs_coord_origin_lower_left = false;
   caps->fs_coord_pixel_center_half_integer = true;
   /* The LCO samp_l opcode covers explicit-LOD sampling and the vertex
    * output path applies no color clamping. */
   caps->fragment_shader_texture_lod = true;
   caps->vertex_color_unclamped = true;
   /* Scissored clears are served by the blitter's scissor-enabled meta draw
    * (loong_clear -> loong_blitter_clear -> util_blitter_clear_scissor): the
    * blitter installs the pipe->clear rectangle for the draw and the driver's
    * viewport ABI carries it as the fragment clip, so only the requested pixels
    * are written.  The state tracker may therefore hand the scissor to
    * pipe->clear instead of lowering the clear to its own quad draw, and the
    * meta draw writes stencil correctly scissored and unscissored. */
   caps->clear_scissored = true;
   /* GL 3.3 gate: instanced arrays, 10_10_10_rev vertex types, texture
    * swizzle, RGB10_A2UI, sampler objects and timer queries are implemented;
    * 330 opens the frontend so the GL 3.3 surface can be reached.
    * LOONG_GLSL_LEVEL is a diagnostic override for geometry-stage work. */
   const unsigned glsl_level = LOONG_DBG_VALUE(glsl_level, 330);
   caps->glsl_feature_level = glsl_level;
   caps->glsl_feature_level_compatibility = glsl_level;
   caps->supported_prim_modes =
      BITFIELD_BIT(MESA_PRIM_POINTS) | BITFIELD_BIT(MESA_PRIM_LINES) |
      BITFIELD_BIT(MESA_PRIM_LINE_LOOP) |
      BITFIELD_BIT(MESA_PRIM_LINE_STRIP) |
      BITFIELD_BIT(MESA_PRIM_TRIANGLES) |
      BITFIELD_BIT(MESA_PRIM_TRIANGLE_STRIP) |
      BITFIELD_BIT(MESA_PRIM_TRIANGLE_FAN) |
      BITFIELD_BIT(MESA_PRIM_QUADS) | BITFIELD_BIT(MESA_PRIM_QUAD_STRIP) |
      BITFIELD_BIT(MESA_PRIM_POLYGON) |
      BITFIELD_BIT(MESA_PRIM_LINES_ADJACENCY) |
      BITFIELD_BIT(MESA_PRIM_LINE_STRIP_ADJACENCY) |
      BITFIELD_BIT(MESA_PRIM_TRIANGLES_ADJACENCY) |
      BITFIELD_BIT(MESA_PRIM_TRIANGLE_STRIP_ADJACENCY);
}

static struct disk_cache *
loong_get_disk_shader_cache(struct pipe_screen *pscreen)
{
   return loong_screen(pscreen)->disk_shader_cache;
}

/* -------------------------------------------------------------------------
 * Resource access tracker
 *
 * No fence is ever polled here: pruning by polling would put one non-blocking
 * wait syscall per touched BO on every submit, and the whole point of the
 * table is to keep the common access (a BO nothing in flight touches) free of
 * waits.  Per-context slots grow during pre-submit preparation.  A read
 * replaces last_use without erasing last_writer, and no capacity eviction
 * drops a fence whose wait failed.
 * ------------------------------------------------------------------------- */

static uint64_t
loong_bo_access_key(struct loong_screen *screen, const struct loong_bo *bo)
{
   uint64_t id = screen->ws->bo_get_id
      ? screen->ws->bo_get_id((struct loong_bo *)bo) : 0;
   return id ? id : (uint64_t)(uintptr_t)bo;
}

static unsigned
loong_bo_access_bucket(uint64_t id)
{
   return (unsigned)((id >> 4) % LOONG_BO_ACCESS_BUCKETS);
}

static struct loong_bo_access *
loong_bo_access_find(struct loong_screen *screen, const struct loong_bo *bo,
                     bool create)
{
   const uint64_t id = loong_bo_access_key(screen, bo);
   const unsigned bucket = loong_bo_access_bucket(id);
   for (struct loong_bo_access *entry = screen->bo_access[bucket]; entry;
        entry = entry->next) {
      if (entry->id == id)
         return entry;
   }
   if (!create)
      return NULL;
   struct loong_bo_access *entry = CALLOC_STRUCT(loong_bo_access);
   if (!entry)
      return NULL;
   entry->bo = (struct loong_bo *)bo;
   entry->id = id;
   entry->next = screen->bo_access[bucket];
   screen->bo_access[bucket] = entry;
   return entry;
}

static struct loong_bo_access_slot *
loong_bo_access_slot_find(struct loong_bo_access *entry,
                          const struct loong_context *owner, bool create)
{
   for (struct loong_bo_access_slot *slot = entry->slots; slot;
        slot = slot->next) {
      if (slot->owner == owner)
         return slot;
   }
   if (!create)
      return NULL;
   struct loong_bo_access_slot *slot =
      CALLOC_STRUCT(loong_bo_access_slot);
   if (!slot)
      return NULL;
   slot->owner = owner;
   slot->next = entry->slots;
   entry->slots = slot;
   entry->count++;
   return slot;
}

bool
loong_screen_bo_access_prepare(struct loong_screen *screen, struct loong_bo *bo,
                                const struct loong_context *owner)
{
   if (!screen || !bo || !owner)
      return false;
   simple_mtx_lock(&screen->bo_access_lock);
   struct loong_bo_access *entry = loong_bo_access_find(screen, bo, true);
   bool ok = entry && loong_bo_access_slot_find(entry, owner, true);
   simple_mtx_unlock(&screen->bo_access_lock);
   return ok;
}

static void
loong_bo_access_drop(struct loong_screen *screen, struct loong_bo_access *entry)
{
   struct loong_bo_access_slot *slot = entry->slots;
   while (slot) {
      struct loong_bo_access_slot *next = slot->next;
      screen->ws->fence_reference(&slot->last_use, NULL);
      screen->ws->fence_reference(&slot->last_writer, NULL);
      FREE(slot);
      slot = next;
   }
   FREE(entry);
}

void
loong_screen_bo_access_record(struct loong_screen *screen, struct loong_bo *bo,
                              struct loong_fence *fence,
                              const struct loong_context *owner, bool writer)
{
   if (!screen || !bo || !fence)
      return;
   simple_mtx_lock(&screen->bo_access_lock);
   struct loong_bo_access *entry = loong_bo_access_find(screen, bo, false);
   struct loong_bo_access_slot *slot =
      entry ? loong_bo_access_slot_find(entry, owner, false) : NULL;
   if (!slot) {
      /* prepare runs before the kernel accepts the submit.  Failing here
       * would otherwise tell CPU map that a published writer does not exist. */
      simple_mtx_unlock(&screen->bo_access_lock);
      abort();
   }
   screen->ws->fence_reference(&slot->last_use, fence);
   if (writer)
      screen->ws->fence_reference(&slot->last_writer, fence);
   /* A later GPU read replaces last_use but must not erase an earlier
    * unretired writer; CPU read still conflicts with that writer. */
   simple_mtx_unlock(&screen->bo_access_lock);
}

struct loong_access_wait {
   struct loong_fence *fence;
   const struct loong_context *owner;
};

int
loong_screen_bo_access_wait(struct loong_screen *screen, struct loong_bo *bo,
                            const void *requester, bool writers_only,
                            uint64_t timeout_ns,
                            struct loong_bo_access_result *result)
{
   if (result)
      memset(result, 0, sizeof(*result));
   if (!screen || !bo)
      return 0;

   simple_mtx_lock(&screen->bo_access_lock);
   struct loong_bo_access *entry = loong_bo_access_find(screen, bo, false);
   const unsigned capacity = entry ? entry->count * 2 : 0;
   struct loong_access_wait *wait =
      capacity ? CALLOC(capacity, sizeof(*wait)) : NULL;
   if (capacity && !wait) {
      simple_mtx_unlock(&screen->bo_access_lock);
      return -1;
   }
   unsigned count = 0, cross = 0, skips = 0;
   for (struct loong_bo_access_slot *slot = entry ? entry->slots : NULL;
        slot; slot = slot->next) {
      struct loong_fence *first =
         writers_only ? slot->last_writer : slot->last_use;
      struct loong_fence *second =
         !writers_only && slot->last_writer != first
            ? slot->last_writer : NULL;
      if (writers_only && slot->last_use &&
          slot->last_use != slot->last_writer)
         skips++;
      if (first) {
         screen->ws->fence_reference(&wait[count].fence, first);
         wait[count++].owner = slot->owner;
         cross += slot->owner != requester;
      }
      if (second) {
         screen->ws->fence_reference(&wait[count].fence, second);
         wait[count++].owner = slot->owner;
         cross += slot->owner != requester;
      }
   }
   simple_mtx_unlock(&screen->bo_access_lock);
   if (result) {
      result->waited = count;
      result->cross_context = cross;
      result->read_skips = skips;
   }

   int ok = count ? 1 : 0;
   for (unsigned i = 0; i < count; ++i) {
      bool signaled = false;
      int ret = screen->ws->fence_wait(wait[i].fence, timeout_ns, &signaled);
      if (ret || !signaled) {
         ok = -1;
         continue;
      }
      simple_mtx_lock(&screen->bo_access_lock);
      struct loong_bo_access *again = loong_bo_access_find(screen, bo, false);
      for (struct loong_bo_access_slot *slot = again ? again->slots : NULL;
           slot; slot = slot->next) {
         if (slot->last_use == wait[i].fence)
            screen->ws->fence_reference(&slot->last_use, NULL);
         if (slot->last_writer == wait[i].fence)
            screen->ws->fence_reference(&slot->last_writer, NULL);
      }
      simple_mtx_unlock(&screen->bo_access_lock);
   }
   for (unsigned i = 0; i < count; ++i)
      screen->ws->fence_reference(&wait[i].fence, NULL);
   FREE(wait);
   return ok;
}

unsigned
loong_screen_bo_access_count(struct loong_screen *screen, struct loong_bo *bo)
{
   if (!screen || !bo)
      return 0;
   unsigned count = 0;
   simple_mtx_lock(&screen->bo_access_lock);
   struct loong_bo_access *entry = loong_bo_access_find(screen, bo, false);
   for (struct loong_bo_access_slot *slot = entry ? entry->slots : NULL;
        slot; slot = slot->next) {
      count += slot->last_use != NULL;
      count += slot->last_writer && slot->last_writer != slot->last_use;
   }
   simple_mtx_unlock(&screen->bo_access_lock);
   return count;
}

unsigned
loong_screen_bo_access_retain(struct loong_screen *screen, struct loong_bo *bo,
                              struct loong_fence **out_fences, unsigned max)
{
   if (!screen || !bo || !out_fences || !max)
      return 0;
   unsigned copied = 0, required = 0;
   simple_mtx_lock(&screen->bo_access_lock);
   struct loong_bo_access *entry = loong_bo_access_find(screen, bo, false);
   for (struct loong_bo_access_slot *slot = entry ? entry->slots : NULL;
        slot; slot = slot->next) {
      if (slot->last_use) {
         if (copied < max)
            screen->ws->fence_reference(&out_fences[copied++], slot->last_use);
         required++;
      }
      if (slot->last_writer && slot->last_writer != slot->last_use) {
         if (copied < max)
            screen->ws->fence_reference(&out_fences[copied++],
                                         slot->last_writer);
         required++;
      }
   }
   simple_mtx_unlock(&screen->bo_access_lock);
   return required;
}

void
loong_screen_bo_access_forget(struct loong_screen *screen, struct loong_bo *bo)
{
   if (!screen || !bo)
      return;
   const uint64_t id = loong_bo_access_key(screen, bo);
   const unsigned bucket = loong_bo_access_bucket(id);
   simple_mtx_lock(&screen->bo_access_lock);
   struct loong_bo_access **link = &screen->bo_access[bucket];
   while (*link) {
      if ((*link)->id == id) {
         struct loong_bo_access *entry = *link;
         bool live = false;
         for (struct loong_bo_access_slot *slot = entry->slots; slot;
              slot = slot->next)
            live |= slot->last_use || slot->last_writer;
         if (live) {
            /* Another Mesa wrapper can still name the same libdrm BO.
             * Keep its fences until the last live access has retired. */
            entry->bo = NULL;
            break;
         }
         *link = entry->next;
         loong_bo_access_drop(screen, entry);
         break;
      }
      link = &(*link)->next;
   }
   simple_mtx_unlock(&screen->bo_access_lock);
}

void
loong_screen_bo_access_fini(struct loong_screen *screen)
{
   if (!screen)
      return;
   simple_mtx_lock(&screen->bo_access_lock);
   for (unsigned b = 0; b < LOONG_BO_ACCESS_BUCKETS; ++b) {
      struct loong_bo_access *entry = screen->bo_access[b];
      while (entry) {
         struct loong_bo_access *next = entry->next;
         loong_bo_access_drop(screen, entry);
         entry = next;
      }
      screen->bo_access[b] = NULL;
   }
   simple_mtx_unlock(&screen->bo_access_lock);
}

static void
loong_screen_destroy(struct pipe_screen *pscreen)
{
   struct loong_screen *screen = loong_screen(pscreen);

   disk_cache_destroy(screen->disk_shader_cache);

   if (screen->border_color_va) {
      if (screen->border_color_shared) {
         /* Borrowed from the winsys' per-VM fixed-address registry: drop
          * the reference and let it destroy the BO/VA when this was the
          * last user. */
         screen->ws->fixed_bo_put(screen->ws, LOONG_BORDER_TABLE_ADDRESS);
         screen->border_color_va = NULL;
         screen->border_color_bo = NULL;
      } else {
         screen->ws->bo_va_unmap(screen->border_color_bo, 0,
                                 LOONG_BORDER_TABLE_SIZE,
                                 screen->border_color_va);
         screen->ws->va_free(screen->border_color_va);
      }
   }
   if (screen->border_color_bo)
      screen->ws->bo_destroy(screen->border_color_bo);
   if (screen->zero_page_va) {
      screen->ws->bo_va_unmap(screen->zero_page_bo, 0, LOONG_ZERO_PAGE_SIZE,
                              screen->zero_page_va);
      screen->ws->va_free(screen->zero_page_va);
      screen->zero_page_va = NULL;
   }
   if (screen->zero_page_bo) {
      screen->ws->bo_destroy(screen->zero_page_bo);
      screen->zero_page_bo = NULL;
   }
   /* Nothing can reference the parked resources any more: the context that
    * could queue draws is gone by the time the screen is destroyed. */
   loong_screen_drain_pending_destroy(screen);
   loong_screen_bo_access_fini(screen);
   simple_mtx_destroy(&screen->bo_access_lock);
   simple_mtx_destroy(&screen->pending_destroy_lock);
   simple_mtx_destroy(&screen->parked_alloc_lock);
   /* Only the screen's own storage: a shared lock belongs to the per-VM fixed
    * object and is released with it, not with this screen. */
   simple_mtx_destroy(&screen->border_color_lock_storage);
   simple_mtx_destroy(&screen->context_lock);
   screen->ws->destroy(screen->ws);
   FREE(screen);
   glsl_type_singleton_decref();
}

static const char *
loong_screen_get_name(struct pipe_screen *pscreen)
{
   struct loong_screen *screen = loong_screen(pscreen);
   const struct loong_winsys_info *info = screen->ws->get_info(screen->ws);

   return info->name[0] ? info->name : "LoongGPU (open)";
}

static int
loong_screen_get_fd(struct pipe_screen *pscreen)
{
   struct loong_screen *screen = loong_screen(pscreen);

   return screen->ws->get_fd ? screen->ws->get_fd(screen->ws) : -1;
}

static uint64_t
loong_screen_get_timestamp(struct pipe_screen *pscreen)
{
   struct loong_screen *screen = loong_screen(pscreen);
   if (!screen->ws->query_timestamp)
      return 0;
   return loong_ticks_to_ns(screen->ws->query_timestamp(screen->ws));
}

static const char *
loong_screen_get_vendor(struct pipe_screen *pscreen)
{
   return "Mesa";
}

static const char *
loong_screen_get_device_vendor(struct pipe_screen *pscreen)
{
   return "Loongson";
}

bool
loong_screen_has_queued_work(struct loong_screen *screen)
{
   simple_mtx_lock(&screen->context_lock);
   for (struct loong_context *ctx = screen->contexts; ctx;
        ctx = ctx->next_context) {
      if (ctx->in_flight_count || ctx->batch_dwords) {
         simple_mtx_unlock(&screen->context_lock);
         return true;
      }
   }
   simple_mtx_unlock(&screen->context_lock);
   return false;
}

static bool
loong_screen_is_format_supported(struct pipe_screen *pscreen,
                                 enum pipe_format format,
                                 enum pipe_texture_target target,
                                 unsigned sample_count,
                                 unsigned storage_sample_count,
                                 unsigned bindings)
{
   return loong_resource_is_format_supported(format, target, sample_count,
                                             storage_sample_count, bindings);
}

struct pipe_screen *
loong_screen_create(struct loong_winsys *ws)
{
   if (!ws || !ws->destroy || !ws->get_info || !ws->bo_create ||
       !ws->bo_import || !ws->bo_export ||
       !ws->bo_map || !ws->bo_unmap || !ws->bo_get_size || !ws->bo_destroy ||
       !ws->va_alloc || !ws->va_alloc_fixed || !ws->va_free ||
       !ws->bo_va_map || !ws->bo_va_unmap ||
       !ws->cs_context_create || !ws->cs_context_destroy ||
       !ws->cs_context_query_reset || !ws->cs_submit ||
       !ws->bo_list_create || !ws->bo_list_destroy ||
       !ws->fence_reference || !ws->fence_wait ||
       !ws->fence_export_fd || !ws->fence_import_fd ||
       !ws->get_info(ws))
      return NULL;

   /* Latch every driver option before any capability or draw path reads
    * loong_dbg.  The screen create is the single point that touches the
    * process environment. */
   loong_debug_init();

   /* The NIR lowering the screen options select (lower_uniforms_to_ubo in
    * particular) builds glsl array types, which need the shared type cache to
    * be alive.  Every other gallium driver takes the same reference in its
    * screen create; without it a shader compile that reaches that lowering -
    * the TGSI path through tgsi_to_nir - aborts on
    * "glsl_type_cache.users > 0". */
   glsl_type_singleton_init_or_ref();

   struct loong_screen *screen = CALLOC_STRUCT(loong_screen);
   if (!screen) {
      glsl_type_singleton_decref();
      return NULL;
   }

   screen->ws = ws;
   simple_mtx_init(&screen->border_color_lock_storage, mtx_plain);
   screen->border_color_lock = &screen->border_color_lock_storage;
   simple_mtx_init(&screen->pending_destroy_lock, mtx_plain);
   simple_mtx_init(&screen->parked_alloc_lock, mtx_plain);
   simple_mtx_init(&screen->context_lock, mtx_plain);
   simple_mtx_init(&screen->bo_access_lock, mtx_plain);
   if (debug_get_bool_option("LOONG_ZERO_PAGE", false))
      loong_screen_map_zero_page(screen);
   if (!loong_screen_init_border_table(screen))
      goto fail_screen;
   screen->no_submit = LOONG_DBG(LOONG_DBG_NO_SUBMIT);
   screen->base.refcnt = 1;
   screen->base.destroy = loong_screen_destroy;
   screen->base.get_name = loong_screen_get_name;
   screen->base.get_vendor = loong_screen_get_vendor;
   screen->base.get_device_vendor = loong_screen_get_device_vendor;
   screen->base.get_screen_fd = loong_screen_get_fd;
   screen->base.get_timestamp = loong_screen_get_timestamp;
   screen->base.context_create = loong_context_create;
   screen->base.is_format_supported = loong_screen_is_format_supported;
   loong_resource_screen_init(&screen->base);
   loong_fence_screen_init(&screen->base);

   loong_init_screen_caps(&screen->base);
   screen->base.get_disk_shader_cache = loong_get_disk_shader_cache;
   screen->disk_shader_cache = disk_cache_create("loong", "loonggpu", 0);
   screen->base.nir_options[MESA_SHADER_VERTEX] = &lco_nir_options;
   screen->base.nir_options[MESA_SHADER_GEOMETRY] = &lco_nir_options;
   screen->base.nir_options[MESA_SHADER_FRAGMENT] = &lco_nir_options;
   screen->base.nir_options[MESA_SHADER_COMPUTE] = &lco_nir_options;

   return &screen->base;

   /* Every object created above is released here, in reverse order, and the
    * winsys stays the caller's: loong_screen_create only takes ownership of it
    * on success (see the header contract).  The unwind has to cover every
    * mutex and the glsl type singleton reference, or a repeatedly failing
    * device or VM bring-up leaks one of each per attempt. */
fail_screen:
   simple_mtx_destroy(&screen->bo_access_lock);
   simple_mtx_destroy(&screen->context_lock);
   simple_mtx_destroy(&screen->pending_destroy_lock);
   simple_mtx_destroy(&screen->parked_alloc_lock);
   simple_mtx_destroy(&screen->border_color_lock_storage);
   FREE(screen);
   glsl_type_singleton_decref();
   return NULL;
}
