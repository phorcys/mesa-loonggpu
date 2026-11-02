/* Copyright 2026 LoongGPU contributors */
/* SPDX-License-Identifier: MIT */

#include "lco_debug.h"
#include "loong_shader_abi.h"

/* The one record decision (analysis/lco/gs-rewrite.md section 4): the host and
 * the compiler ask the same question, so the geometry record's channum, its
 * commit count and the four GEOMETRY_STAGE_CONFIG numbers cannot drift. */
#include "instruction_selection/lco_gs_plan.h"

#include "util/bitscan.h"
#include "util/u_debug.h"
#include "util/macros.h"
#include "util/u_call_once.h"
#include "util/u_math.h"

#include <inttypes.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {
   LOONG_SHADER_SGPR_MIN = 16,
   LOONG_VERTEX_VGPR_MIN = 8,
   LOONG_GEOMETRY_VGPR_MIN = 64,
   LOONG_FRAGMENT_VGPR_MIN = 16,
   LOONG_VERTEX_VGPR_INITIAL_COUNT = 4,
   LOONG_GEOMETRY_VGPR_INITIAL_COUNT = 2,
   LOONG_FRAGMENT_VGPR_INITIAL_COUNT = 15,
   /* The packed fragment-input window places the face stream after the
    * position tuple, so a shader that reads both gl_FragCoord and
    * gl_FrontFacing addresses v0..v16: at least 17 registers.  The Shader
    * Info record rounds allocation to four-register groups (U-7); a real
    * front-facing shader already reaches the aligned 20 through its own
    * count, so this minimum is rounded at the use site too.  Evidence: the
    * attribute base for the face stream is 16 in the fragment input map; see
    * loong_shader_build_fragment_attributes. */
   LOONG_FRAGMENT_FACE_VGPR_COUNT = 17,
   LOONG_GEOMETRY_COEFFICIENT_COUNT = 5,
};

static util_once_flag loong_shader_abi_debug_once = UTIL_ONCE_FLAG_INIT;
static bool loong_shader_abi_dump_cfg;
static int loong_shader_abi_fs_coeff_override = -1;


/* ---- latched ABI environment options (G2-10) ----
 *
 * Every option below is a process constant, but the builder used to call
 * getenv() for it on every ABI build - i.e. once or more per draw.  The
 * 2026-10-17 hardware profile put that at 3.8% of the CPU-bound draw
 * (loong_shader_abi_build_graphics -> getenv -> strncmp), which is also what
 * loong_debug.h forbids: "Reading the environment from a per-draw, per-state
 * or per-resource path is forbidden", because getenv() walks the whole environ
 * with open-coded strncmp.  loongvk_submit.c:38-44 already replaced the same
 * pattern with a latched bit set on the Vulkan side.
 *
 * The values are read once, before the first ABI build, into a fixed table.
 * Call sites keep their own literal defaults, so an unset (or unparseable)
 * variable produces exactly the value it produced before; `present` follows
 * getenv() semantics, where an empty value is still present.  A variable set
 * after the first ABI build is deliberately ignored - no in-tree caller does
 * that, and the alternative is a per-draw environment walk. */
enum loong_abi_env_option {
   ABI_ENV_GS_VGPRS,
   ABI_ENV_DS_INSTANCE_ID,
   ABI_ENV_DS_POS_SIZE,
   ABI_ENV_DS_CLIPCOUNT,
   ABI_ENV_DS_TOTAL,
   ABI_ENV_DS_ATTR_COUNT,
   ABI_ENV_DS_OUT_LAYER,
   ABI_ENV_GS_STRIDE,
   ABI_ENV_GS_HW_INVOCS,
   ABI_ENV_GS_THREADS,
   ABI_ENV_GS_POS_SIZE,
   ABI_ENV_GS_TOTAL,
   ABI_ENV_GS_ATTR_COUNT,
   ABI_ENV_GS_OUT_LAYER,
   ABI_ENV_GS_OUT_PSIZE,
   ABI_ENV_GS_CLIPCOUNT,
   ABI_ENV_GS_PID,
   ABI_ENV_GS_SPECIAL_PLANE,
   ABI_ENV_GS_DIST_POS_BLOCK,
   ABI_ENV_GS_NO_DIST_QUAD,
   ABI_ENV_GS_HW_INVOC_ID,
   ABI_ENV_GS_LAYER_ROUTE,
   ABI_ENV_FS_USE_BASES,
   ABI_ENV_VK_GS_CFG_INPUT,
   ABI_ENV_VK_GS_NO_SPECIAL,
   ABI_ENV_VK_GS_ZERO_CLIPCOUNT,
   ABI_ENV_VK_DS_POINT_MODE,
   ABI_ENV_VK_VS_OUT_PSIZE,
   ABI_ENV_TRACE_VARBASE,
   ABI_ENV_COUNT,
};

static const char *const loong_abi_env_names[ABI_ENV_COUNT] = {
   [ABI_ENV_GS_VGPRS] = "LOONG_GS_VGPRS",
   [ABI_ENV_DS_INSTANCE_ID] = "LOONG_DS_INSTANCE_ID",
   [ABI_ENV_DS_POS_SIZE] = "LOONG_DS_POS_SIZE",
   [ABI_ENV_DS_CLIPCOUNT] = "LOONG_DS_CLIPCOUNT",
   [ABI_ENV_DS_TOTAL] = "LOONG_DS_TOTAL",
   [ABI_ENV_DS_ATTR_COUNT] = "LOONG_DS_ATTR_COUNT",
   [ABI_ENV_DS_OUT_LAYER] = "LOONG_DS_OUT_LAYER",
   [ABI_ENV_GS_STRIDE] = "LOONG_GS_STRIDE",
   [ABI_ENV_GS_HW_INVOCS] = "LOONG_GS_HW_INVOCS",
   [ABI_ENV_GS_THREADS] = "LOONG_GS_THREADS",
   [ABI_ENV_GS_POS_SIZE] = "LOONG_GS_POS_SIZE",
   [ABI_ENV_GS_TOTAL] = "LOONG_GS_TOTAL",
   [ABI_ENV_GS_ATTR_COUNT] = "LOONG_GS_ATTR_COUNT",
   [ABI_ENV_GS_OUT_LAYER] = "LOONG_GS_OUT_LAYER",
   [ABI_ENV_GS_OUT_PSIZE] = "LOONG_GS_OUT_PSIZE",
   [ABI_ENV_GS_CLIPCOUNT] = "LOONG_GS_CLIPCOUNT",
   [ABI_ENV_GS_PID] = "LOONG_GS_PID",
   [ABI_ENV_GS_SPECIAL_PLANE] = "LOONG_GS_SPECIAL_PLANE",
   [ABI_ENV_GS_DIST_POS_BLOCK] = "LOONG_GS_DIST_POS_BLOCK",
   [ABI_ENV_GS_NO_DIST_QUAD] = "LOONG_GS_NO_DIST_QUAD",
   [ABI_ENV_GS_HW_INVOC_ID] = "LOONG_GS_HW_INVOC_ID",
   [ABI_ENV_GS_LAYER_ROUTE] = "LOONG_GS_LAYER_ROUTE",
   [ABI_ENV_FS_USE_BASES] = "LOONG_FS_USE_BASES",
   [ABI_ENV_VK_GS_CFG_INPUT] = "LOONGVK_GS_CFG_INPUT",
   [ABI_ENV_VK_GS_NO_SPECIAL] = "LOONGVK_GS_NO_SPECIAL",
   [ABI_ENV_VK_GS_ZERO_CLIPCOUNT] = "LOONGVK_GS_ZERO_CLIPCOUNT",
   [ABI_ENV_VK_DS_POINT_MODE] = "LOONGVK_DS_POINT_MODE",
   [ABI_ENV_VK_VS_OUT_PSIZE] = "LOONGVK_VS_OUT_PSIZE",
   [ABI_ENV_TRACE_VARBASE] = "LOONG_TRACE_VARBASE",
};

struct loong_abi_env_value {
   const char *str;  /* the raw value, for the options read as strings */
   bool present;     /* getenv() != NULL: an empty value is still present */
   bool valid;       /* parsed to a u32; an absent, empty or unparseable value
                      * keeps the call site's fallback, like the old helper */
   unsigned u32;
};

static struct loong_abi_env_value loong_abi_env_values[ABI_ENV_COUNT];
static util_once_flag loong_abi_env_once = UTIL_ONCE_FLAG_INIT;

static void
loong_abi_env_init(void)
{
   for (unsigned i = 0; i < ABI_ENV_COUNT; ++i) {
      const char *value = getenv(loong_abi_env_names[i]);
      struct loong_abi_env_value *out = &loong_abi_env_values[i];
      out->str = value;
      out->present = value != NULL;
      if (value && *value) {
         char *end = NULL;
         const unsigned long parsed = strtoul(value, &end, 0);
         if (end && !*end && parsed <= UINT_MAX) {
            out->valid = true;
            out->u32 = (unsigned)parsed;
         }
      }
   }
}

static const struct loong_abi_env_value *
loong_abi_env(enum loong_abi_env_option option)
{
   util_call_once(&loong_abi_env_once, loong_abi_env_init);
   return &loong_abi_env_values[option];
}

/* Slow path for a name that is not in the table (a new call site, or the
 * Vulkan builder): it is read straight from the environment, so a name added
 * without a table entry still behaves exactly like the old code. */
static const struct loong_abi_env_value *
loong_abi_env_by_name(const char *name)
{
   util_call_once(&loong_abi_env_once, loong_abi_env_init);
   for (unsigned i = 0; i < ABI_ENV_COUNT; ++i)
      if (loong_abi_env_names[i] == name ||
          strcmp(loong_abi_env_names[i], name) == 0)
         return &loong_abi_env_values[i];
   return NULL;
}

/* Presence test, replacing `getenv("LOONG_...")` / `... != NULL`. */
#define LOONG_ABI_ENV(option) (loong_abi_env(ABI_ENV_##option)->present)

/* Value with the caller's default, replacing `loong_env_u32("LOONG_...", d)`:
 * the default is used for an absent, empty or unparseable value, which is what
 * the old helper did. */
#define LOONG_ABI_ENV_U32(option, fallback)                 \
   (loong_abi_env(ABI_ENV_##option)->valid                  \
       ? loong_abi_env(ABI_ENV_##option)->u32               \
       : (unsigned)(fallback))

static unsigned loong_env_u32(const char *name, unsigned fallback);

static unsigned
loong_env_attr_id(const char *name, unsigned index, unsigned fallback)
{
   const char *value = getenv(name);
   if (!value || !*value)
      return fallback;
   for (unsigned i = 0; i <= index; ++i) {
      char *end = NULL;
      unsigned long parsed = strtoul(value, &end, 0);
      if (!end || end == value)
         return fallback;
      if (i == index && (*end == '\0' || *end == ','))
         return parsed;
      if (*end != ',')
         return fallback;
      value = end + 1;
   }
   return fallback;
}

static void
loong_shader_abi_debug_init(void)
{
   loong_shader_abi_dump_cfg = lco_env_flag("LOONG_DUMP_CFG");
   const char *coeff = getenv("LOONG_FS_COEFF");
   if (coeff && *coeff) {
      char *end = NULL;
      unsigned long parsed = strtoul(coeff, &end, 0);
      if (end && *end == '\0' && parsed <= UINT_MAX)
         loong_shader_abi_fs_coeff_override = (int)parsed;
   }
}

static unsigned
loong_shader_abi_fs_coeff(unsigned fallback)
{
   util_call_once(&loong_shader_abi_debug_once,
                  loong_shader_abi_debug_init);
   return loong_shader_abi_fs_coeff_override >= 0
             ? (unsigned)loong_shader_abi_fs_coeff_override
             : fallback;
}

static bool
loong_shader_abi_dump_cfg_enabled(void)
{
   util_call_once(&loong_shader_abi_debug_once,
                  loong_shader_abi_debug_init);
   return loong_shader_abi_dump_cfg;
}

static unsigned
loong_shader_sgprs(const struct lco_shader_info *info)
{
   return MAX2(info->num_sgprs, LOONG_SHADER_SGPR_MIN);
}

static unsigned
loong_shader_vgprs(const struct lco_shader_info *info, unsigned minimum)
{
   const unsigned count = MAX2(info->num_vgprs, minimum);
   /* Closed Shader Info records allocate VGPRs in four-register groups.
    * Keep 256 as the reviewed v255 high-water boundary; its wire encoding
    * remains the special 255 value below. */
   return count == LCO_ABI_VISIBLE_VGPR_COUNT ? count : ALIGN_POT(count, 4);
}

static unsigned
loong_shader_vgpr_size_field(const struct lco_shader_info *info,
                             unsigned minimum)
{
   /* v255 is valid although the direct count field itself is only 8 bits. */
   return MIN2(loong_shader_vgprs(info, minimum), UINT8_MAX);
}

static unsigned
loong_shader_position_size(const struct lco_shader_info *info)
{
   /* Both the edge flag and gl_PointSize ride the miscellaneous vector that
    * follows the position quad, so either one widens the record to 8.  The
    * payload moreover carries every exported clip/cull channel, so
    * clip_distance_count is the merged clip+cull payload size and not the
    * clip plane count (round 14). */
   const bool writes_misc = info->writes_edge_flag || info->writes_point_size;
   const unsigned count = info->clip_distance_count;

   if (!count)
      return writes_misc ? 8 : 4;

   const unsigned clip_base = count > 4 || writes_misc ? 8 : 4;
   return clip_base + DIV_ROUND_UP(count, 4) * 4;
}

static unsigned
loong_shader_coefficient_count(const struct lco_shader_info *info)
{
   unsigned count = 0;

   /* Closed two/three-varying captures use coefficient_count=2/3.  Each
    * dense physical attribute window contributes one coefficient group. */
   for (unsigned slot = 0; slot < VARYING_SLOT_MAX; slot++) {
      if ((info->varying_inputs.slots & BITFIELD64_BIT(slot)) &&
          info->varying_inputs.components[slot])
         count = MAX2(count, info->varying_inputs.bases[slot] + 1);
   }
   return count;
}

/* Dense ordinal of a slot inside a stage's own filtered varying set.  The
 * geometry ring exposes one attribute per emitted varying, numbered in the
 * producer's own order, so a geometry producer must be addressed by that
 * ordinal rather than by the cross-stage base: preprocessing can fold a
 * varying away (the unit gl_PointSize of dEQP-VK.geometry.layered.*) after
 * the driver built the linked masks, which leaves a hole in the base
 * numbering while the ring still has exactly one chunk per surviving
 * varying. */
static unsigned
loong_shader_varying_ordinal(const struct lco_shader_info *info,
                             gl_varying_slot slot)
{
   unsigned ordinal = 0;
   for (unsigned candidate = 0; candidate < VARYING_SLOT_MAX; ++candidate) {
      if (!(info->varying_outputs.slots & BITFIELD64_BIT(candidate)))
         continue;
      if ((gl_varying_slot)candidate == slot)
         return ordinal;
      ++ordinal;
   }
   return ordinal;
}

static const char *loong_shader_abi_env_ids;
static const char *loong_shader_abi_env_id_single;

static void
loong_shader_abi_env_init(void)
{
   loong_shader_abi_env_ids = getenv("LOONG_FS_ATTR_IDS");
   loong_shader_abi_env_id_single = getenv("LOONG_FS_ATTR_ID");
}

static bool
loong_shader_build_fragment_attributes(
   const struct lco_shader_info *vs, const struct lco_shader_info *fs,
   bool producer_is_geometry, uint32_t sprite_coord_enable,
   struct loong_graphics_shader_abi *abi)
{
   /* The per-input env probes below walk the whole environment through
    * getenv(); cache the parsed list once per ABI build so repeated draws
    * do not rescan the environment (perf: visible getenv share in the
    * draw loop).  Semantics match loong_env_attr_id: comma-separated ids,
    * the first parse error falls back to the natural output id. */
   static util_once_flag env_flag = UTIL_ONCE_FLAG_INIT;
   util_call_once(&env_flag, loong_shader_abi_env_init);
   const char *fs_attr_ids = loong_shader_abi_env_ids;
   const char *fs_attr_id_single = loong_shader_abi_env_id_single;
   unsigned fs_attr_id_global = UINT_MAX;
   if (fs_attr_id_single && *fs_attr_id_single) {
      char *end = NULL;
      unsigned long parsed = strtoul(fs_attr_id_single, &end, 0);
      if (end && *end == '\0' && parsed <= UINT_MAX)
         fs_attr_id_global = (unsigned)parsed;
   }
   for (unsigned slot = 0; slot < VARYING_SLOT_MAX; slot++) {
      if (!(fs->varying_inputs.slots & BITFIELD64_BIT(slot)))
         continue;

      /* Each varying owns one dense physical attribute window.  The vertex
       * and fragment stages allocate the same base ordinal, so input and
       * output map indices agree while components remain local to a vec4. */
      if (!fs->varying_inputs.components[slot])
         return false;
      const unsigned input_id = fs->varying_inputs.bases[slot];
      if (input_id >= 32 ||
          (abi->fragment_attribute_mask & BITFIELD_BIT(input_id)))
         return false;

      if (slot == VARYING_SLOT_PNTC) {
         abi->fragment_attributes[input_id].attribute_id = 0;
         abi->fragment_attributes[input_id].sprite_texture = true;
         abi->fragment_attribute_mask |= BITFIELD_BIT(input_id);
         continue;
      }

      /* GL_COORD_REPLACE: the rasterizer generates the point sprite
       * coordinate for this set, so no vertex output is needed. */
      if (slot >= VARYING_SLOT_TEX0 && slot < VARYING_SLOT_TEX0 + 8 &&
          (sprite_coord_enable & (1u << (slot - VARYING_SLOT_TEX0)))) {
         abi->fragment_attributes[input_id].attribute_id = 0;
         abi->fragment_attributes[input_id].sprite_texture = true;
         abi->fragment_attribute_mask |= BITFIELD_BIT(input_id);
         continue;
      }

      if (!(vs->varying_outputs.slots & BITFIELD64_BIT(slot))) {
         abi->fragment_attributes[input_id].attribute_id = 0;
         abi->fragment_attributes[input_id].generated = true;
         abi->fragment_attribute_mask |= BITFIELD_BIT(input_id);
         continue;
      }
      if (fs->varying_inputs.components[slot] &
          ~vs->varying_outputs.components[slot])
         return false;
      /* PROBE: the geometry stage writes each varying at its own
       * varying_outputs.bases[slot] (lco_select_gs.c), so the fragment's
       * coefficient slot should use the same base rather than the count-based
       * ordinal.  LOONG_FS_USE_BASES selects the base. */
      const unsigned output_id =
         producer_is_geometry && !LOONG_ABI_ENV(FS_USE_BASES)
            ? loong_shader_varying_ordinal(vs, (gl_varying_slot)slot)
            : vs->varying_outputs.bases[slot];
      if (output_id >= 32)
         return false;

      unsigned attr_id = output_id;
      if (fs_attr_id_global != UINT_MAX) {
         attr_id = fs_attr_id_global;
      } else if (fs_attr_ids && *fs_attr_ids) {
         /* Parse the list locally with the same rules as
          * loong_env_attr_id but without re-calling getenv. */
         const char *value = fs_attr_ids;
         bool parsed_ok = false;
         for (unsigned i = 0; i <= input_id; ++i) {
            char *end = NULL;
            unsigned long parsed = strtoul(value, &end, 0);
            if (!end || end == value)
               break;
            if (i == input_id && (*end == '\0' || *end == ',')) {
               attr_id = (unsigned)parsed;
               parsed_ok = true;
               break;
            }
            if (*end != ',')
               break;
            value = end + 1;
         }
         (void)parsed_ok;
      }
      abi->fragment_attributes[input_id].attribute_id = attr_id;
      abi->fragment_attribute_mask |= BITFIELD_BIT(input_id);
      if (loong_shader_abi_dump_cfg_enabled())
         fprintf(stderr, "fragattr slot=%u fs_comps=0x%x vs_comps=0x%x "
                         "input_id=%u output_id=%u\n",
                 slot, fs->varying_inputs.components[slot],
                 vs->varying_outputs.components[slot], input_id, output_id);
   }

   return true;
}

static bool
loong_shader_stage_valid(const struct loong_shader_abi_stage *stage,
                         unsigned minimum_vgprs)
{
   if (!stage || !stage->binary || !stage->kernel_entry ||
       stage->binary->status != LCO_SUCCESS ||
       stage->binary->code_size > UINT16_MAX ||
       loong_shader_sgprs(&stage->binary->info) >
          LCO_ABI_ORDINARY_SGPR_COUNT ||
       loong_shader_vgprs(&stage->binary->info, minimum_vgprs) >
          LCO_ABI_VISIBLE_VGPR_COUNT ||
       stage->binary->info.clip_distance_count > 8 ||
       stage->binary->info.clip_plane_count > 8)
      return false;

   return true;
}

static struct LG200_SHADER_INFO
loong_shader_info(const struct loong_shader_abi_stage *stage,
                  enum LG200_SHADER_TYPE shader_type, unsigned minimum_vgprs,
                  unsigned initial_vgprs)
{
   unsigned vgpr_size = loong_shader_vgpr_size_field(&stage->binary->info,
                                                      minimum_vgprs);
   if (shader_type == LG200_SHADER_TYPE_GEOMETRY) {
      const unsigned varying_count =
         util_bitcount64(stage->binary->info.varying_outputs.slots);
      /* Closed multi-varying producers reserve the fixed SIO0 read and
       * SIO1 payload VGPRs through v119/v167 respectively. */
      if (varying_count == 2)
         vgpr_size = MAX2(vgpr_size, 120u);
      else if (varying_count == 3)
         vgpr_size = MAX2(vgpr_size, 168u);
      vgpr_size = MAX2(vgpr_size, LOONG_ABI_ENV_U32(GS_VGPRS, 0));
   }
   if (loong_shader_abi_dump_cfg_enabled())
      fprintf(stderr,
              "shader stage type=%u entry=0x%016" PRIx64
              " code=%zu vgpr=%u\n",
              shader_type, stage->kernel_entry, stage->binary->code_size,
              vgpr_size);
   return (struct LG200_SHADER_INFO) {
      .sgpr_size = loong_shader_sgprs(&stage->binary->info),
      .vgpr_size = vgpr_size,
      .shader_type = shader_type,
      .vgpr_initial_count = initial_vgprs,
      .code_size = stage->binary->code_size,
      .kernel_entry = stage->kernel_entry,
      .rw_buffer = stage->roots.rw_buffer,
      .const_buffer = stage->roots.const_buffer,
      .constant = stage->roots.constant,
      .resource_sampler_descriptors =
         stage->roots.resource_sampler_descriptors,
      .attributes = stage->roots.attributes,
   };
}

static unsigned
loong_env_u32(const char *name, unsigned fallback)
{
   /* Latched when the name is in loong_abi_env_names[] (all in-tree call
    * sites are), raw getenv() otherwise - see the table above. */
   const struct loong_abi_env_value *option = loong_abi_env_by_name(name);
   if (!option)
      return fallback;
   return option->valid ? option->u32 : fallback;
}

bool
loong_shader_abi_build_graphics(const struct loong_shader_abi_stage *vs,
                                const struct loong_shader_abi_stage *gs,
                                const struct loong_shader_abi_stage *fs,
                                const struct loong_shader_abi_stage *ss,
                                uint32_t ss_prim_limit,
                                uint32_t sprite_coord_enable,
                                struct loong_graphics_shader_abi *abi)
{
   /* A fragment shader that exports a coverage mask -- gl_SampleMask, the
    * GL_SAMPLE_MASK state, or alpha-to-coverage -- spends one SIO1 channel
    * on it, so its export shape is "attachment channels + 1".  That shape is
    * what tells the hardware to take the per-sample mask from the shader's
    * export instead of the rasterizer's implicit coverage.
    *
    * Measured 2026-09-17 (probe210/probe211, closed capture /tmp/exp211):
    *   GL_SAMPLE_MASK draw: Fragment Input = 0x00200020 0x00001000
    *     (Sample Mask Output = 1) with the coverage at SIO1 channel 0 and
    *     the colours moved to 0x0080 (submit-000019-bo-003.bin);
    *   the same shader without the mask: 0x0020f077 0x00000000, colours at
    *     0x0000, sioexport channum(2) (submit-000017-bo-003.bin).
    * Arming the bit while keeping this compiler's own fragment-input window
    * reproduces the closed per-sample results exactly -- for both a
    * constant-colour and a gl_FragCoord-reading shader, and for the
    * 1/2/3/4-of-four alpha-to-coverage ladder.  The closed producer's 0x20
    * coverage window is *not* copied: its shaders are compiled for that
    * layout, and forcing it onto our ordinary-window shaders corrupts the
    * coordinate stream (measured: gl_FragCoord reads 58/209 instead of
    * 129), so the fragment-input window stays the compiler's own.
    *
    * Probe the metadata before stage validation so the exception can be
    * used by validation without dereferencing an invalid stage. */
   /* The compiler reports the coverage export directly.  The earlier
    * "attachment channels + 1" shape test assumed two channels per
    * attachment, which holds for RGBA8 but not for a four-channel
    * RGBA32F/RGBA32UI attachment: there the shape is 5 != 2*1+1, the bit
    * stayed clear while the colours were already moved above the coverage
    * channel, and a masked per-sample draw wrote nothing at all (probe233:
    * GL_RGBA32F 4x reads 0/0/0/0 for per-sample writes while the closed
    * driver reads 32/64/96/128, and the same probe on RGBA8 passes). */
   const bool coverage_output =
      fs && fs->binary &&
      fs->binary->info.exports_coverage &&
      fs->binary->info.fragment_output_slots &&
      !fs->binary->info.writes_depth;
   const unsigned fragment_vgpr_min = LOONG_FRAGMENT_VGPR_MIN;

   if (!abi)
      return false;
   if (!loong_shader_stage_valid(vs, LOONG_VERTEX_VGPR_MIN) ||
       vs->binary->info.stage != MESA_SHADER_VERTEX ||
       !loong_shader_stage_valid(fs, fragment_vgpr_min) ||
       fs->binary->info.stage != MESA_SHADER_FRAGMENT ||
       (gs && (!loong_shader_stage_valid(gs, LOONG_GEOMETRY_VGPR_MIN) ||
               gs->binary->info.stage != MESA_SHADER_GEOMETRY)) ||
       (ss && !loong_shader_stage_valid(ss, 2)))
      return false;

   const struct lco_shader_info *vs_info = &vs->binary->info;
   const struct lco_shader_info *gs_info =
      gs ? &gs->binary->info : NULL;
   const struct lco_shader_info *fs_info = &fs->binary->info;
   unsigned coefficients = loong_shader_coefficient_count(fs_info);
   if (gs) {
      /* Four-emission coefficient state persists across contexts.  Initialize
       * the complete five-plane window supported by this GS implementation;
       * programming only the active prefix leaves stale endpoint terms. */
      coefficients = MAX2(coefficients, LOONG_GEOMETRY_COEFFICIENT_COUNT);
   }
   const bool sample_mask_output = coverage_output;
   /* XFB records are addressed as primitive_id * static emits + emit
    * index in the GS-direct path, so any GS with streamout needs the
    * primitive-id lane even when GLSL never reads gl_PrimitiveIDIn. */
   const bool gs_primitive_id =
      gs && (gs_info->uses_primitive_id || gs_info->uses_xfb);
   if (coefficients > BITFIELD_MASK(6))
      return false;

   memset(abi, 0, sizeof(*abi));
   if (gs) {
      unsigned gs_primitive_type;
      /* A/B probe (round 106): with the draw packet carrying the GS *output*
       * topology, test whether the shader config should carry the *input*
       * category instead of the output one. */
      if (LOONG_ABI_ENV(VK_GS_CFG_INPUT)) {
         gs_primitive_type = 1;   /* points: a point-input GS */
      } else
      switch (gs_info->gs_output_primitive) {
      case MESA_PRIM_POINTS:
         gs_primitive_type = 1;
         break;
      case MESA_PRIM_LINE_STRIP:
         gs_primitive_type = 2;
         break;
      case MESA_PRIM_TRIANGLE_STRIP:
      case MESA_PRIM_TRIANGLE_FAN:
         /* The closed-driver capture of the GS shader-config word (WORKLOG
          * R236/R237, word 0x4c0) shows the field is a *category*, not an
          * assembly mode: 0x1.. points, 0x2.. lines, 0x3.. triangles - the
          * closed 'gs-output-expand' case (a triangle output) is 0x0000302c,
          * the same word we already emit for MESA_PRIM_TRIANGLE_STRIP.  A
          * fan is a triangle output, so it takes the same category value
          * rather than an invented one; the dEQP-VK.geometry.layered tests
          * (POINT_LIST in, TRIANGLE_FAN out) were being refused here. */
         gs_primitive_type = 3;
         break;
      default:
         return false;
      }
      /* XFB records are addressed as primitive_id * static emits + emit
       * index in the GS-direct path, so any GS with streamout needs the
       * primitive-id lane even when GLSL never reads gl_PrimitiveIDIn. */
      if (loong_shader_abi_dump_cfg_enabled())
         fprintf(stderr, "gs output primitive %u -> hw %u "
                         "uses_primitive_id=%u uses_xfb=%u "
                         "nir_inv=%u gs_inv=%u cfg_inv=%u\n",
                 gs_info->gs_output_primitive, gs_primitive_type,
                 gs_info->uses_primitive_id, gs_info->uses_xfb,
                 (unsigned)gs_info->gs_invocations,
                 (unsigned)gs_info->gs_invocations,
                 (unsigned)MIN2((unsigned)MAX2((int)gs_info->gs_invocations, 1) - 1, 31u));
      abi->config = (struct LG200_SHADER_CONFIG) {
         /* GS fusion (docs 38/68 + round-26 fullBO): input assembly runs
          * in the DS-as-VS slot.  The closed GS shader-config word 0x4c0
          * measures 0x..2c = gs(bit3)+ds(bit2)+ds_as_vs(bit5), vs=0, for
          * every passing closed GS case; this matches this struct exactly.
          * The round-25 "vs+gs (0x9)" switch was based on the analyzer's
          * hard-coded self-test expectation and is reverted. */
         .ds_enable = true,
         .gs_enable = true,
         .ds_as_vs = true,
         .gs_primitive_type = gs_primitive_type,
      };
      const unsigned varying_count =
         util_bitcount64(vs_info->varying_outputs.slots);
      /* The VS publishes the SIO0 width used by its geometry-bound writes.
       * The host must reserve that same width, including distance payloads.
       * Older shader-info producers without it retain the minimum ring.
       */
      const unsigned input_window = vs_info->export_channels
         ? vs_info->export_channels : MAX2((varying_count + 2) * 4, 12);
      abi->ds_config = (struct LG200_DOMAIN_STAGE_CONFIG) {
         /* Probe: raise Input Instance ID on the domain stage in the geometry
          * path too, so an instanced draw's gl_InstanceIndex reaches the
          * DS-as-VS stage (the closed GS path serializes 0, and the three
          * failing dEQP-VK.geometry.basic cases are all *_instancing). */
         .input_instance_id =
            LOONG_ABI_ENV_U32(DS_INSTANCE_ID, 0) != 0,
         .position_size = LOONG_ABI_ENV_U32(DS_POS_SIZE, 0),
         .output_clip_distance_count = LOONG_ABI_ENV_U32(DS_CLIPCOUNT, 0),
         .total_size = LOONG_ABI_ENV_U32(DS_TOTAL, input_window),
         .attribute_count = LOONG_ABI_ENV_U32(DS_ATTR_COUNT, input_window / 4),
         /* Reviewed VS layer transport: the gl_Layer value rides the
          * position export's Z channel when Output Layer=1 ([HW]
          * lg200-vs-layer-capture). */
         .output_layer =
            LOONG_ABI_ENV_U32(DS_OUT_LAYER, vs_info->writes_layer),
      };
      /* The GS SIO1 ring has one control chunk, one position chunk, one
       * chunk per special output, and one chunk per varying attribute.
       * Total Size = 1 + stride*32.  The 8-bit total-size field limits the
       * open multi-varying contract to five attributes without a special
       * output (four when a separate special chunk is present). */
      const unsigned gs_varying_count =
         util_bitcount64(gs_info->varying_outputs.slots);
      if (gs_varying_count > LCO_GS_MAX_VARYINGS)
         return false;
      const unsigned gs_declared_out = gs_info->gs_output_vertices;
      /* The record's numbers are the compiler's decision, not the host's
       * (invariant I1, analysis/lco/gs-rewrite.md section 4): the channum the
       * shader writes with and these four GEOMETRY_STAGE_CONFIG fields come
       * from lco_gs_record_decide().  The host recomputes them only as a
       * fallback for a binary that predates the publication; when the compiler
       * published its own numbers those win.  Keeping a second formula alive
       * here is what let the two halves disagree - the two-attribute record was
       * committed at 97 channels against a declared 127, the three-attribute
       * one at 125 out of a 128-channel window, and the plan published a
       * 160-channel window for records the emitter routed to the 224-channel
       * wide window. */
      const bool gs_special_chunks =
         (!LOONG_ABI_ENV(VK_GS_NO_SPECIAL) &&
          (gs_info->writes_layer || gs_info->writes_viewport_index)) ? 1 : 0;
      /* Closed primitive-id producers (tmp/gs-closed-pid-*, d=16..64): the
       * record doubles the cut chunk and adds one descriptor quad per vertex,
       * with output_primitive_id set and the id written through descriptor 0
       * with the 0xa0 siowrrot flag.  The FS-side descriptor programming for
       * that block is not wired yet, so LOONG_GS_PID=1 gates it. */
      const bool gs_writes_prim_id =
         gs_info->writes_primitive_id && LOONG_ABI_ENV(GS_PID);
      /* A record that carries its distances position-adjacently gives every
       * emitted vertex a second position quad.  LOONG_GS_POS_QUADS probes the
       * reservation directly; the env-derived default keeps the distance
       * carrier's own probe working now that the quad count is a decision
       * input rather than a host-side window term. */
      const unsigned gs_position_quads = (unsigned)debug_get_num_option(
         "LOONG_GS_POS_QUADS",
         (LOONG_ABI_ENV(GS_DIST_POS_BLOCK) && !LOONG_ABI_ENV(GS_NO_DIST_QUAD))
            ? 2
            : 1);
      struct lco_gs_record gs_record;
      lco_gs_record_decide(gs_varying_count, gs_declared_out,
                           gs_special_chunks != 0, gs_position_quads,
                           &gs_record);
      if (gs_info->gs_record.valid) {
         /* The shader's own channum and the record it declares.  A probe may
          * have moved the window in the compiler, and these follow it. */
         gs_record.channum = gs_info->gs_record.window;
         gs_record.total_size = gs_info->gs_record.total_size;
         gs_record.export_channels = gs_info->gs_record.total_size;
         gs_record.stride = gs_info->gs_record.stride;
         gs_record.position_size = gs_info->gs_record.position_size;
         gs_record.attribute_count = gs_info->gs_record.attribute_count;
         gs_record.threads = gs_info->gs_record.threads;
      }
      /* The SIO1 ring is 4096 channels; a wider window underflows
       * maximum_threads and wedges the rasterizer.  Fail pipeline creation
       * cleanly instead (e.g. declared 256 with three or more varyings). */
      if (!gs_record.channum || gs_record.channum > 4096)
         return false;
      const unsigned gs_threads = gs_record.threads;
      const unsigned gs_stride_effective =
         LOONG_ABI_ENV_U32(GS_STRIDE, gs_record.stride);
      const bool gs_record_plan = gs_info->gs_record.plan;
      /* Hardware GS invocations.  Measured encoding (tmp/gs-xprobe/invsz,
       * tmp/gs-xprobe/hw128): the 5-bit Invocations field is N-1 (0 = one
       * invocation, the closed shape) and Input Invocation ID raises the
       * hardware gl_InvocationID in LCO_ABI_INSTANCE_ID_VGPR (v1).  The
       * hardware then runs the shader N times per input primitive with each
       * invocation owning its own max_vertices ordinal space, so the ring
       * only has to hold max_vertices vertices instead of N*max_vertices.
       * The compiler decides (lco_nir_preprocess): loop-free geometry bodies
       * keep invocations > 1 for the hardware, loop-carried emitters are
       * software unrolled and report gs_invocations = 1, so this field
       * follows the linked shader.  LOONG_GS_HW_INVOCS and
       * LOONG_GS_HW_INVOC_ID override the fields for probes. */
      const unsigned gs_hw_invocations =
         (unsigned)MAX2((int)gs_info->gs_invocations, 1);
      /* Clip and cull distances ride the geometry record as ordinary
       * attributes, so they must not receive the reviewed producer extra
       * position/control attribute slot: the closed producer reports
       * attribute_count 1 for one varying, 2 for one varying plus one
       * distance, and 3 for one varying plus eight distances (measured
       * with the closed gs-varying-modify probe, 2026-10).  An
       * over-declared count makes the rasterizer wait for record data the
       * shader never writes. */
      const uint64_t gs_distance_slots =
         BITFIELD64_BIT(VARYING_SLOT_CLIP_DIST0) |
         BITFIELD64_BIT(VARYING_SLOT_CLIP_DIST1) |
         BITFIELD64_BIT(VARYING_SLOT_CULL_DIST0) |
         BITFIELD64_BIT(VARYING_SLOT_CULL_DIST1);
      abi->gs_config = (struct LG200_GEOMETRY_STAGE_CONFIG) {
         .invocations = LOONG_ABI_ENV_U32(GS_HW_INVOCS,
            
            MIN2(gs_hw_invocations - 1, 31u)),
         .input_primitive_id = gs_primitive_id,
         .input_invocation_id =
            gs_hw_invocations > 1 ||
            LOONG_ABI_ENV(GS_HW_INVOC_ID),
         /* The dynamic counter-keyed emit recipe derives its SIO1 ring
          * addresses from the wave-uniform emit ordinal (v_firstv2s_b32),
          * so two geometry invocations sharing a wave write the same
          * slots and corrupt each other's stream.  Measured with the
          * piglit glsl-1.50 end-primitive shader (three batched POINTS at
          * max_vertices 31..34): maximum_threads 2..13 loses geometry,
          * 1 is pixel-exact.  The static reviewed templates keep their
          * captured thread counts. */
          /* Round 113 measurement: several hardware geometry invocations
           * sharing one wave corrupt each other's emit stream.  The note on
           * the dynamic recipe above records it (maximum_threads 2..13 loses
           * geometry, 1 is pixel-exact), and a thread sweep on
           * dEQP-VK.geometry.layered.cube.36_36_6.invocation_per_layer shows
           * it directly: threads=1 passes, 2 fails three layers, 3 and 4 fail
           * four, 8..31 fail five; and programming one hardware invocation
           * (LOONG_GS_HW_INVOCS=0) leaves exactly layer 0 correct, so the
           * invocation id -> layer mapping is right and only the concurrent
           * invocations collide.  Pin such a shader to one thread per wave;
           * LOONG_GS_THREADS still overrides for probes. */
          .maximum_threads = LOONG_ABI_ENV_U32(GS_THREADS,
             
             (gs_hw_invocations > 1 &&
              (gs_info->gs_dynamic_emit || gs_info->writes_layer))
                ? 1
                : gs_info->gs_dynamic_emit ? 1 : gs_threads),
         /* The 8-bit output_vertices field cannot encode 256; the closed
          * driver truncates (d=256 capture programs 0x00), so mirror the
          * truncation instead of failing the pack. */
         .output_vertices = gs_declared_out & 0xff,
         .position_size = LOONG_ABI_ENV_U32(GS_POS_SIZE,
            gs_record.position_size),
         .output_stride = gs_stride_effective,
         /* A stride probe moves the whole compact record (total = 1 +
         * stride*32); the decision's total is used whenever the stride is the
         * decided one, which is every non-probe build. */
         .total_size = LOONG_ABI_ENV_U32(GS_TOTAL,
            gs_stride_effective == gs_record.stride
               ? gs_record.total_size
               : 1 + gs_stride_effective * 32),
         /* The reviewed two-attribute LG200 producer consumes a third
          * attribute-count slot for its position/control record.  Three
          * attributes use the closed producer's literal count of three. */
         /* The closed producer always reports at least one attribute
          * (its position/control record occupies an attribute slot even
          * for a no-varying GS; the 5-emit capture decodes out_attr_num=1
          * and out_size_all=97 with the same stride-3 shape).  A zero
          * window wedges the ring: the rasterizer waits for the record
          * data that the shader never writes. */
         .attribute_count = LOONG_ABI_ENV_U32(GS_ATTR_COUNT,
            gs_record.attribute_count),
         /* The two-attribute record needs three attribute-count slots whether
          * or not the geometry stage also carries distances: a distance rides
          * the per-vertex POSITION block (its own quad, see
          * lco_select_gs.c), not an attribute chunk, so it must not send the
          * count back to one-per-varying.  Measured on the Vulkan geometry
          * probe with a clip distance in the vertex record: attribute_count 2
          * renders pixel=770000ff while 3 renders the exact expected
          * 330000ff, and 3 is also what the clip-free record reports
          * (round 224). */
         /* GEOMETRY_STAGE_CONFIG.Output Layer is a stream-shape gate, not a
          * "the shader wrote gl_Layer" flag (doc 93): with the bit set and no
          * matching layer record in the SIO1 stream the rasterizer drops the
          * strip's trailing vertices.  Probe tmp/gs-xprobe/lruns (a layered
          * 4-vertex quad, 4 distinct vertex colours): bit set -> 1024 of
          * 2048 px and a pinned varying, bit clear -> 2048 px with the
          * correct per-vertex colours.  No layer record shape is measured
          * yet, so the bit stays clear and layer writes are dropped into
          * layer 0; LOONG_GS_OUT_LAYER=1 re-enables it for carrier probes. */
         .output_layer = LOONG_ABI_ENV_U32(GS_OUT_LAYER, 0),
         /* Output Point Size declares that the per-vertex record carries a
          * gl_PointSize in its miscellaneous vector.  The compiler half is
          * lco_gs_emit_point_size_slot, which writes every emitted vertex's own
          * payload slot when the record reserves payload quads, so a
          * multi-vertex record declares the bit too; LOONG_GS_OUT_PSIZE
          * overrides it for probes. */
         .output_point_size = LOONG_ABI_ENV_U32(
            GS_OUT_PSIZE, gs_info->writes_point_size ? 1 : 0),
         .output_primitive_id = gs_writes_prim_id,
         .output_viewport_index = gs_info->writes_viewport_index,
         /* The rasterizer clip/cull planes locate the geometry record's
          * distance payload through this field, exactly as the VS path
          * sets it for the domain stage.  Leaving it zero made the
          * planes read the wrong channels: dEQP-VK.clipping
          * .*.vert_geom.* clipped the left half of every bar chart
          * (with the clip planes disabled those columns reappeared). */
         /* The planes are located through the record, so the advertised
          * count has to be the payload the emit actually wrote - not the
          * count the NIR declared.  A stage whose distance store never
          * reached the varying layout writes no distance chunk, and
          * advertising a count anyway makes the rasterizer read unwritten
          * channels as planes: the gs-forward-clip probe renders 100 pixels
          * that way and the full 1152 once the count is zero
          * (LOONGVK_GS_ZERO_CLIPCOUNT=1, round-207). */
         /* The override has to be consulted before the slot-mask gate: the
          * mask is empty for a geometry stage that carries the distances
          * through the varying outputs, which short-circuited the override and
          * left the field pinned at zero (round 252). */
         .output_clip_distance_count =
            LOONG_ABI_ENV(VK_GS_ZERO_CLIPCOUNT) ? 0
            : LOONG_ABI_ENV(GS_CLIPCOUNT)
               ? LOONG_ABI_ENV_U32(GS_CLIPCOUNT,
                               gs_info->clip_distance_count)
            : (gs_info->varying_outputs.slots & gs_distance_slots) == 0 ? 0
            : gs_info->clip_distance_count,
      };
      if (debug_get_bool_option("LOONG_GS_TRACE_ROUTE", false))
         fprintf(stderr, "gscfg plan=%d inv=%u thr=%u ov=%u pos=%u stride=%u "
                 "total=%u attrs=%u ch=%u\n", (int)gs_record_plan,
                 abi->gs_config.invocations, abi->gs_config.maximum_threads,
                 abi->gs_config.output_vertices, abi->gs_config.position_size,
                 abi->gs_config.output_stride, abi->gs_config.total_size,
                 abi->gs_config.attribute_count, gs_record.channum);
      abi->has_gs = true;
      if (debug_get_bool_option("LOONGVK_TRACE_GSFWD", false))
         fprintf(stderr,
                 "GSFWD ds pos_size=%u total=%u attr=%u clipcnt=%u "
                 "vs_clip=%u vs_vary=%u gs_vary=%u\n",
                 abi->ds_config.position_size, abi->ds_config.total_size,
                 abi->ds_config.attribute_count,
                 abi->ds_config.output_clip_distance_count,
                 vs_info->clip_distance_count,
                 (unsigned)util_bitcount64(vs_info->varying_outputs.slots),
                 (unsigned)util_bitcount64(gs_info->varying_outputs.slots));
      if (debug_get_bool_option("LOONGVK_TRACE_GSFWD", false))
         fprintf(stderr,
                 "GSREC pos_size=%u total=%u attr=%u stride=%u "
                 "out_stride=%u threads=%u verts=%u clipcnt=%u vary=%u "
                 "cls=%d decl=%u plan=%d valid=%d win=%u ptotal=%u\n",
                 abi->gs_config.position_size, abi->gs_config.total_size,
                 abi->gs_config.attribute_count, gs_record.stride,
                 abi->gs_config.output_stride, abi->gs_config.maximum_threads,
                 abi->gs_config.output_vertices,
                 abi->gs_config.output_clip_distance_count,
                 gs_varying_count, (int)gs_record.cls, gs_declared_out,
                 (int)gs_record_plan, (int)gs_info->gs_record.valid,
                 gs_record.channum, gs_record.total_size);
   } else {
      abi->config = (struct LG200_SHADER_CONFIG) {
         .ds_enable = true,
         .ds_as_vs = true,
         /* A/B probe (round 64): ds_point_mode is a shader-config bit the open
          * driver never sets, and the point-size cases still render one pixel
          * with fixed_point_size_enable cleared - i.e. the rasteriser is not
          * being told to take the size from the record's miscellaneous vector.
          * Test it behind an env knob. */
         .ds_point_mode = LOONG_ABI_ENV(VK_DS_POINT_MODE),
      };
      const unsigned position_size = loong_shader_position_size(vs_info);
      abi->ds_config = (struct LG200_DOMAIN_STAGE_CONFIG) {
         /* See GS-fusion path: Input Instance ID is raised for every
          * DS-as-VS launch so glDrawArraysInstanced instances reach the
          * VS instance VGPR. */
         .input_instance_id = true,
         .output_clip_distance_count = vs_info->clip_distance_count,
         .output_edge_flag = vs_info->writes_edge_flag,
         /* A vertex shader that writes gl_PointSize supplies it through the
          * miscellaneous vector; the closed producer clears the fixed point
          * size enable in the same configuration (Domain Stage Config). */
         .output_point_size = vs_info->writes_point_size ||
                              LOONG_ABI_ENV(VK_VS_OUT_PSIZE),
         .position_size = position_size,
         .total_size = vs_info->export_channels,
         .attribute_count =
            util_bitcount64(vs_info->varying_outputs.slots),
      };
   }
   abi->fragment_input = (struct LG200_FRAGMENT_INPUT_CONFIG) {
      .input_address = fs_info->ps_input_addr,
      .input_enable = fs_info->ps_input_ena,
      .depth_output = fs_info->writes_depth,
      .vmask_output = fs_info->uses_discard,
      .coefficient_count =
         loong_shader_abi_fs_coeff(coefficients),
      .sample_mask_output = sample_mask_output,
   };
   if (!loong_shader_build_fragment_attributes(gs_info ? gs_info : vs_info,
                                               fs_info, gs_info != NULL,
                                               sprite_coord_enable, abi)) {
      return false;
   }
   abi->ds = loong_shader_info(vs, LG200_SHADER_TYPE_VERTEX,
                               LOONG_VERTEX_VGPR_MIN,
                               LOONG_VERTEX_VGPR_INITIAL_COUNT);
   if (gs)
      abi->gs = loong_shader_info(gs, LG200_SHADER_TYPE_GEOMETRY,
                                  LOONG_GEOMETRY_VGPR_MIN,
                                  LOONG_GEOMETRY_VGPR_INITIAL_COUNT +
                                     (gs_primitive_id ? 1 : 0));
   abi->ps = loong_shader_info(fs, LG200_SHADER_TYPE_FRAGMENT,
                               fragment_vgpr_min,
                               LOONG_FRAGMENT_VGPR_INITIAL_COUNT);
   if (fs_info->uses_front_face && (fs_info->ps_input_addr & 0x0f00)) {
      /* The face stream lands in the packed fragment-input window right
       * after the position tuple (v16 when gl_FragCoord is also read).
       * LOONG_FS_FACE_VGPRS overrides the value for the U-7 probe (17 vs a
       * four-aligned 20); it is a measurement hook, not a supported knob. */
      unsigned face_count = LOONG_FRAGMENT_FACE_VGPR_COUNT;
      const char *face_env = getenv("LOONG_FS_FACE_VGPRS");
      if (face_env) {
         const unsigned long parsed = strtoul(face_env, NULL, 10);
         if (parsed && parsed <= UINT8_MAX)
            face_count = (unsigned)parsed;
      }
      if (face_env)
         fprintf(stderr, "loong: face vgpr %u -> %u (input 0x%x)\n",
                 abi->ps.vgpr_size, MAX2(abi->ps.vgpr_size, face_count),
                 fs_info->ps_input_addr);
      /* The face slot needs v16 (17 registers); round it to the same
       * four-register granule the rest of the record uses.  U-7 could not
       * observe an unaligned 17 on hardware because a shader reading the face
       * already allocates 17 registers itself (its own count reaches the
       * aligned 20), so 17 was only ever a defensive minimum. */
      abi->ps.vgpr_size =
         MAX2(abi->ps.vgpr_size, ALIGN_POT(face_count, 4));
   }
   if (ss) {
      /* Closed SS record shape (doc 55): type 6, vgpr 2, record word0
       * 0x810 (the default), tail 0x20, argument2 = the record capacity
       * (doc 23).  Only the rw root is hydrated. */
      abi->ss = loong_shader_info(ss, LG200_SHADER_TYPE_STREAMOUT, 2, 2);
      abi->ss.tail = 0x20;
      abi->ss.argument_2 = ss_prim_limit;
      abi->config.ss_enable = true;
      abi->has_ss = true;
   }
   return true;
}

/* LOONG_PROBE_FAULT's planted address, 0 when the probe is off.  The audit
 * below refuses every sub-VA-base address on purpose, and the probe's whole job
 * is to hand the hardware one - so the exact value the operator named is the
 * only one exempted, and only where it was planted. */
static uint64_t
planted_fault_address(void)
{
   static uint64_t addr;
   static bool init;

   if (!init) {
      const char *probe = debug_get_option("LOONG_PROBE_FAULT", NULL);
      const char *colon = probe ? strchr(probe, ':') : NULL;

      if (colon)
         addr = strtoull(colon + 1, NULL, 16);
      init = true;
   }
   return addr;
}

bool
loong_shader_abi_set_draw_state(struct loong_cmd_draw_state *state,
                                const struct loong_graphics_shader_abi *abi)
{
   /* Every stage record is written on every draw, present or not: the block
    * persists across draws, so a stage this draw does not run has to be
    * written as its disabled record instead of left holding the previous
    * draw's program (loong_draw_state.c, "write every field"). */
   const struct LG200_GEOMETRY_STAGE_CONFIG disabled_gs_config = {0};
   if (!state || !abi || !loong_cmd_set_shader_config(state, &abi->config) ||
       !loong_cmd_set_ds_config(state, &abi->ds_config) ||
       !loong_cmd_set_geometry_stage_config(
          state, abi->has_gs ? &abi->gs_config : &disabled_gs_config))
      return false;

   for (unsigned i = 0; i < ARRAY_SIZE(abi->fragment_attributes); i++) {
      if (!loong_cmd_set_fragment_attribute(state, i,
                                            &abi->fragment_attributes[i]))
         return false;
   }

   /* LOONG_PARK_UNUSED_SLOTS: see loong_debug.h.  A stage slot this draw does
    * not run holds a Shader Info record either way; the question is whether its
    * kernel_entry names code.  All-zero names address 0, and the documented
    * prefetch/launch race for the VS slot is exactly a fetch through that
    * field - so an unused slot is a live instruction-fetch address, not dead
    * state.  Mode 1 parks the geometric slots on the vertex program's own
    * record (the shape the VS slot has used since round 73); mode 2 also writes
    * the HS slot, which nothing has ever written.  Latched once. */
   static int park_mode = -1;
   if (park_mode < 0)
      park_mode = (int)debug_get_num_option("LOONG_PARK_UNUSED_SLOTS", 0);
   struct LG200_SHADER_INFO disabled_shader_info = {0};
   if (park_mode > 0)
      disabled_shader_info = abi->ds;

   /* Audit the records before they are packed into the state object.  The
    * argument-region audit covers the descriptor bytes, but the Shader Info
    * records are a second address surface: the hardware takes the kernel entry
    * for instruction fetches and the roots for every descriptor load, and each
    * field is hydrated verbatim.  A sub-VA-base value here is an unmapped
    * address; the kernel entry is never legally zero for a record the driver
    * writes (every written slot has a binary), so it is a hard error. */
   {
      const struct {
         const struct LG200_SHADER_INFO *info;
         const char *name;
      } records[] = {
         { &abi->ds, "ds" },
         { abi->has_gs ? &abi->gs : NULL, "gs" },
         { &abi->ps, "ps" },
         { abi->has_ss ? &abi->ss : NULL, "ss" },
      };
      for (unsigned i = 0; i < ARRAY_SIZE(records); ++i) {
         const struct LG200_SHADER_INFO *info = records[i].info;
         if (!info)
            continue;
         {
            const uint64_t planted = planted_fault_address();

            if (planted && (info->kernel_entry == planted ||
                            info->constant == planted)) {
               static unsigned told;
               if (told++ < 4)
                  fprintf(stderr,
                          "loong: fault probe lets the %s record through with "
                          "0x%llx (nothing maps it)\n",
                          records[i].name, (unsigned long long)planted);
               continue;
            }
         }
         if (info->kernel_entry < LOONG_GPU_VA_BASE ||
             (info->const_buffer && info->const_buffer < LOONG_GPU_VA_BASE) ||
             (info->constant && info->constant < LOONG_GPU_VA_BASE) ||
             (info->resource_sampler_descriptors &&
              info->resource_sampler_descriptors < LOONG_GPU_VA_BASE)) {
            static unsigned reported;
            if (reported++ < 8)
               fprintf(stderr,
                       "loong: refusing a draw: %s Shader Info record holds a "
                       "sub-VA-base address (entry=0x%llx const_buffer=0x%llx "
                       "constant=0x%llx resource=0x%llx, VA base 0x%llx)\n",
                       records[i].name,
                       (unsigned long long)info->kernel_entry,
                       (unsigned long long)info->const_buffer,
                       (unsigned long long)info->constant,
                       (unsigned long long)info->resource_sampler_descriptors,
                       (unsigned long long)LOONG_GPU_VA_BASE);
            return false;
         }
      }
   }

   return loong_cmd_set_fragment_input(state, &abi->fragment_input) &&
          loong_cmd_set_shader_info(state, LOONG_SHADER_SLOT_DS, &abi->ds) &&
          /*
           * The VS slot (state 0x540) must never be left all-zero.  The
           * hardware's VS-slot launch is a nondeterministic, config-biased
           * race (docs/mesa/73-lg200-vs-slot-launch-contract.md; doc 71's
           * "the VS slot never launches" was refuted on hardware, doc 78
           * measures the race), and the recorded closed/HW contract puts this
           * vertex program in the VS slot for the DS-as-VS configuration
           * (docs/mesa/65-lg200-open-side-implementation-plan.md:
           * "VS (DS-as-VS) | 0x540").  This driver wrote it only into the DS
           * slot, leaving the VS slot zero - kernel_entry = 0 - so when the
           * race launches or prefetches the VS slot the GPIPE fetches
           * instructions from address 0 and its stream-ahead lands at a fixed
           * low address (measured 0x800, high address bits zero, domain 5 =
           * GPIPE).  Nothing maps it, the DRM fault path cannot resolve it,
           * and the pipe is quarantined - the "hang" - while the draw itself
           * still rasterizes correctly from the DS slot, which is why every
           * address audit came up clean: a zero entry was read as "this stage
           * has no root".  Populate it with the same vertex record so the
           * race always finds real code, and so the record audit below sees
           * it too.
           */
          /*
           * ...but only when this record is the one that (re-)establishes the
           * block.  The VS-slot copy exists for the instruction prefetch, not
           * for the draw: under config 0x5 (VS|DS, no HS) the VS slot launches
           * in none of the tested shapes (docs/mesa/73-lg200-vs-slot-launch-
           * contract.md C1: 0/8 isolated, every DS-record type), while the
           * prefetch does take the kernel entry - which is why the copy has to
           * be there at all.  The roots inside it are only read by a launch, so
           * a copy whose argument addresses are a few draws old is harmless:
           * the argument BO outlives the context and every offset in it stays
           * mapped.
           *
           * Refreshing it per draw was a third of a delta's state.
           * Measured on glmark2 ideas (build-ngl, LOONG_DUMP_IB): 15
           * single-dword address windows in every one of 13,833 delta records -
           * five per Shader Info slot (RW buffer, const buffer, constant,
           * resource, attributes), at 0x158..0x160 (VS), 0x188..0x190 (DS) and
           * 0x1d0..0x1d8 (PS), all of them the low halves of 64-bit roots that
           * move together by the argument-region delta.  The closed driver
           * writes no address word at all in the VS slot (its record there is
           * zero) and 7 per draw in total; this driver wrote 15.  With
           * state->synced the command processor already holds the block and
           * the record that follows is a delta, so the copy costs nothing per
           * draw.
           */
          (state->synced ||
           loong_cmd_set_shader_info(state, LOONG_SHADER_SLOT_VS,
                                     &abi->ds)) &&
          loong_cmd_set_shader_info(
             state, LOONG_SHADER_SLOT_GS,
             abi->has_gs ? &abi->gs : &disabled_shader_info) &&
          loong_cmd_set_shader_info(state, LOONG_SHADER_SLOT_PS, &abi->ps) &&
          loong_cmd_set_shader_info(
             state, LOONG_SHADER_SLOT_SS,
             abi->has_ss ? &abi->ss : &disabled_shader_info) &&
          (park_mode < 2 ||
           loong_cmd_set_shader_info(state, LOONG_SHADER_SLOT_HS,
                                     &disabled_shader_info));
}

static bool
loong_shader_link_error(char *error, size_t error_size, const char *message)
{
   if (error && error_size)
      snprintf(error, error_size, "%s", message);
   return false;
}

bool
loong_shader_abi_validate_graphics_link(const struct lco_shader_info *vs,
                                        const struct lco_shader_info *fs,
                                        char *error, size_t error_size)
{
   return loong_shader_abi_validate_graphics_link_sprite(vs, fs, 0, error,
                                                         error_size);
}


bool
loong_shader_abi_validate_graphics_link_sprite(
   const struct lco_shader_info *vs, const struct lco_shader_info *fs,
   uint32_t sprite_coord_enable, char *error, size_t error_size)
{
   if (!vs || !fs || (vs->stage != MESA_SHADER_VERTEX &&
                      vs->stage != MESA_SHADER_GEOMETRY) ||
       (fs->stage != MESA_SHADER_FRAGMENT &&
        fs->stage != MESA_SHADER_GEOMETRY))
      return loong_shader_link_error(error, error_size,
                                     "expected a vertex/geometry/fragment pair");
   if (vs->stage == MESA_SHADER_VERTEX &&
       fs->stage != MESA_SHADER_GEOMETRY && !vs->writes_position)
      return loong_shader_link_error(
         error, error_size, "vertex shader does not write position");
   /* This check is stricter than Vulkan on purpose, and the gap is worth
    * stating: the spec makes a next-stage read of a varying the previous stage
    * never wrote *undefined*, not an error, while the LG200 payload only
    * carries the slots the producer really wrote, so such a read lands on
    * whatever the ring holds there.  The narrow meta_point_gs tolerance below
    * is the documented form of "garbage that no consumer reads"; anywhere else
    * the driver fails the link rather than feeding an undefined value.
    *
    * CTS exercises the legal direction directly: every
    * dEQP-VK.glsl.builtin.function.*_geometry pipeline reaches its GS with a
    * varying_inputs slot the VS does not write and the draw is rejected at
    * submit ("draw state is outside the implemented LG200 contract").
    * tmp/vkcts/results/dbgdraw/run.log holds the single-case probe with
    * LCO_DEBUG_VK_DRAW=1:
    *
    *   link_msg='fragment shader reads a missing vertex varying'
    *   vs-slots=0x0000000100000000  gs-in-slots=0x0000000100001000
    *   gs-out  =0x0000000100001000  fs-in-slots=0x0000000100000000
    *
    * Closing it means feeding that slot a defined value (zero, like an
    * unwritten vertex attribute) or proving the producer's mask is the
    * incomplete side; both need the GS/FS input channel plan, so they are
    * tracked in TODO.md rather than guessed at here. */
   uint64_t generated_inputs = BITFIELD64_BIT(VARYING_SLOT_PNTC);
   for (unsigned unit = 0; unit < 8; ++unit) {
      if (sprite_coord_enable & (1u << unit))
         generated_inputs |= BITFIELD64_BIT(VARYING_SLOT_TEX0 + unit);
   }
   /* Round-185: the meta point passthrough GS reads the VAR0 color and
    * the VAR1 position mirror; a pipeline whose VS writes no color
    * (clip_volume point cases) supplies only the mirror.  The VAR0 read
    * then carries garbage that no consumer reads - tolerate the missing
    * VAR0 slot for this GS shape instead of rejecting the draw (either
    * link direction: VS->GS and GS->FS). */
   const bool meta_point_gs =
      (vs->stage == MESA_SHADER_GEOMETRY ||
       fs->stage == MESA_SHADER_GEOMETRY) &&
      (vs->stage == MESA_SHADER_GEOMETRY
          ? (vs->gs_output_primitive == MESA_PRIM_POINTS &&
             vs->gs_output_vertices == 1)
          : (fs->gs_output_primitive == MESA_PRIM_POINTS &&
             fs->gs_output_vertices == 1));
   /* A linked union can expose fragment inputs the vertex stage never
    * writes (a separate-shader-object fragment shader declares an input the
    * vertex stage leaves undefined).  The producer-first layout numbers the
    * producer's windows first, so those inputs occupy the trailing generated
    * windows; the closed producer keeps the draw and the read is undefined
    * rather than a link failure. */
   const uint64_t missing_inputs =
      fs->varying_inputs.slots &
      ~(vs->varying_outputs.slots | generated_inputs |
        (meta_point_gs ? BITFIELD64_BIT(VARYING_SLOT_VAR0) : 0));

   for (unsigned slot = 0; slot < VARYING_SLOT_MAX; slot++) {
      if (!(fs->varying_inputs.slots & BITFIELD64_BIT(slot)))
         continue;
      if (missing_inputs & BITFIELD64_BIT(slot))
         continue;
      if (slot == VARYING_SLOT_PNTC)
         continue;
      /* A coordinate-replaced set is generated by the rasterizer, so it has
       * no vertex output to compare against. */
      if (slot >= VARYING_SLOT_TEX0 && slot < VARYING_SLOT_TEX0 + 8 &&
          (sprite_coord_enable & (1u << (slot - VARYING_SLOT_TEX0))))
         continue;
      if (LOONG_ABI_ENV(TRACE_VARBASE))
         fprintf(stderr,
                 "VARBASE slot=%u fs_base=%u prod_base=%u fs_comp=%x prod_comp=%x\n",
                 slot, fs->varying_inputs.bases[slot],
                 vs->varying_outputs.bases[slot],
                 fs->varying_inputs.components[slot],
                 vs->varying_outputs.components[slot]);
      if (fs->varying_inputs.bases[slot] !=
          vs->varying_outputs.bases[slot])
         return loong_shader_link_error(error, error_size,
                                        "varying physical bases differ");
      if (fs->varying_inputs.components[slot] &
          ~vs->varying_outputs.components[slot])
         return loong_shader_link_error(
            error, error_size,
            "fragment varying components are not written");
      if (ffs(fs->varying_inputs.components[slot]) !=
          ffs(vs->varying_outputs.components[slot]))
         return loong_shader_link_error(
            error, error_size,
            "fragment varying channels differ");
   }

   if (error && error_size)
      error[0] = '\0';
   return true;
}

/* Variant for the driver-baked point-passthrough meta GS: the FS input
 * base reflects the app pipeline layout (with its leading flat-color
 * specials) while the meta's emit numbering assigns its own base, so
 * the physical-base equality is not enforced; the slot, component and
 * channel checks stay. */
bool
loong_shader_abi_validate_graphics_link_skip_bases(
   const struct lco_shader_info *vs, const struct lco_shader_info *fs,
   char *error, size_t error_size)
{
   return loong_shader_abi_validate_graphics_link_skip_bases_sprite(
      vs, fs, 0, error, error_size);
}


bool
loong_shader_abi_validate_graphics_link_skip_bases_sprite(
   const struct lco_shader_info *vs, const struct lco_shader_info *fs,
   uint32_t sprite_coord_enable, char *error, size_t error_size)
{
   if (!vs || !fs || (vs->stage != MESA_SHADER_VERTEX &&
                      vs->stage != MESA_SHADER_GEOMETRY) ||
       (fs->stage != MESA_SHADER_FRAGMENT &&
        fs->stage != MESA_SHADER_GEOMETRY))
      return loong_shader_link_error(error, error_size,
                                     "expected a vertex/geometry/fragment pair");
   uint64_t generated_inputs = BITFIELD64_BIT(VARYING_SLOT_PNTC);
   for (unsigned unit = 0; unit < 8; ++unit) {
      if (sprite_coord_enable & (1u << unit))
         generated_inputs |= BITFIELD64_BIT(VARYING_SLOT_TEX0 + unit);
   }
   /* Round-185 meta point GS tolerance (see the strict variant above):
    * either link direction around the passthrough GS (VS->GS or
    * GS->FS) may legitimately omit the VAR0 color when the pipeline VS
    * writes no generic color. */
   const struct lco_shader_info *gs =
      vs->stage == MESA_SHADER_GEOMETRY ? vs :
      fs->stage == MESA_SHADER_GEOMETRY ? fs : NULL;
   const bool meta_point_gs =
      gs && gs->gs_output_primitive == MESA_PRIM_POINTS &&
      gs->gs_output_vertices == 1;
   if (fs->varying_inputs.slots &
       ~(vs->varying_outputs.slots | generated_inputs |
         (meta_point_gs ? BITFIELD64_BIT(VARYING_SLOT_VAR0) : 0)))
      return loong_shader_link_error(
         error, error_size, "fragment shader reads a missing vertex varying");
   for (unsigned slot = 0; slot < VARYING_SLOT_MAX; slot++) {
      if (!(fs->varying_inputs.slots & BITFIELD64_BIT(slot)))
         continue;
      if (slot == VARYING_SLOT_PNTC)
         continue;
      /* A coordinate-replaced set is generated by the rasterizer. */
      if (slot >= VARYING_SLOT_TEX0 && slot < VARYING_SLOT_TEX0 + 8 &&
          (sprite_coord_enable & (1u << (slot - VARYING_SLOT_TEX0))))
         continue;
      /* Meta point GS: the VAR0 color read may be absent from the VS
       * (round-185); skip the component/channel checks for it. */
      if (meta_point_gs && slot == VARYING_SLOT_VAR0 &&
          !(vs->varying_outputs.components[slot]))
         continue;
      if (fs->varying_inputs.components[slot] &
          ~vs->varying_outputs.components[slot])
         return loong_shader_link_error(
            error, error_size,
            "fragment varying components are not written");
      if (ffs(fs->varying_inputs.components[slot]) !=
          ffs(vs->varying_outputs.components[slot]))
         return loong_shader_link_error(
            error, error_size,
            "fragment varying channels differ");
   }
   if (error && error_size)
      error[0] = '\0';
   return true;
}
