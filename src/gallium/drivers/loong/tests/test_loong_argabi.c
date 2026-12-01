/* Copyright 2026 LoongGPU contributors */
/* SPDX-License-Identifier: MIT */

/* Descriptor/argument ABI subsystem tests (gallium_review_02 Phase 3 item 5):
 * the packed argument region's table layout (no overlap, everything inside
 * LOONG_ARGUMENT_REQUIRED_SIZE, the compiler-root identities), the post-pack
 * region audit, and the shared address test every descriptor packer calls.
 * Needs no context and no GPU. */

#include "loonggpu/common/loong_cmd.h"
#include "loonggpu/compiler/lco_abi.h"
#include "loong_descriptor.h"
#include "loong_resource.h"
#include "loong_state.h"
#include "loong_test_mock.h"

#include <stdint.h>
#include <stdio.h>
#include <string.h>

static bool
test_address_contains(void *data, uint64_t address, uint64_t size)
{
   (void)data;
   const uint64_t base = UINT64_C(0x100000000), length = UINT64_C(0x100000000);
   return address >= base && address - base < length &&
          size <= length - (address - base);
}
static const struct loong_address_space test_space = {test_address_contains, NULL};

static void
test_argument_region_abi(void)
{
   /* The argument region is a hand-packed layout: every table and every
    * constant data window has to fit inside LOONG_ARGUMENT_REQUIRED_SIZE and
    * no two of them may overlap, or one table's slots alias another's.  The GS
    * resource table used to run 0x340 bytes past its window into the VS/GS
    * SSBO tables, so a GS sampling five or more units left the storage
    * descriptors holding image records - base/stride/format read as another
    * layout, i.e. a wild GPU address on the next storage access. */
   {
      static const struct {
         const char *name;
         unsigned offset;
         unsigned bytes;
      } tables[] = {
         { "fs-resource", LOONG_ARGUMENT_RESOURCE_DESCRIPTOR_OFFSET,
           LOONG_ARGUMENT_RESOURCE_DESCRIPTOR_SLOTS *
              LOONG_DESCRIPTOR_SLOT_SIZE },
         { "vs-resource", LOONG_ARGUMENT_VS_RESOURCE_DESCRIPTOR_OFFSET,
           LOONG_ARGUMENT_RESOURCE_DESCRIPTOR_SLOTS *
              LOONG_DESCRIPTOR_SLOT_SIZE },
         { "gs-resource", LOONG_ARGUMENT_GS_RESOURCE_DESCRIPTOR_OFFSET,
           LOONG_ARGUMENT_GS_RESOURCE_DESCRIPTOR_BYTES },
         { "attributes", LOONG_ARGUMENT_ATTRIBUTE_DESCRIPTOR_OFFSET,
           LOONG_MAX_VERTEX_ELEMENTS * 4 * sizeof(uint32_t) },
         { "xfb", LOONG_ARGUMENT_XFB_DESCRIPTOR_OFFSET,
           4 * 4 * sizeof(uint32_t) },
         { "vs-ubo", LOONG_ARGUMENT_VS_UBO_DESCRIPTOR_OFFSET,
           LOONG_MAX_UBO_BINDINGS * 4 * sizeof(uint32_t) },
         { "fs-ubo", LOONG_ARGUMENT_FS_UBO_DESCRIPTOR_OFFSET,
           LOONG_MAX_UBO_BINDINGS * 4 * sizeof(uint32_t) },
         { "gs-ubo", LOONG_ARGUMENT_GS_UBO_DESCRIPTOR_OFFSET,
           LOONG_MAX_UBO_BINDINGS * 4 * sizeof(uint32_t) },
         { "fs-ssbo", LOONG_ARGUMENT_FS_SSBO_DESCRIPTOR_OFFSET,
           LOONG_MAX_SHADER_BUFFERS * 4 * sizeof(uint32_t) },
         { "vs-ssbo", LOONG_ARGUMENT_VS_SSBO_DESCRIPTOR_OFFSET,
           LOONG_MAX_SHADER_BUFFERS * 4 * sizeof(uint32_t) },
         { "gs-ssbo", LOONG_ARGUMENT_GS_SSBO_DESCRIPTOR_OFFSET,
           LOONG_MAX_SHADER_BUFFERS * 4 * sizeof(uint32_t) },
         { "xfb-index", LOONG_ARGUMENT_XFB_INDEX_DESCRIPTOR_OFFSET,
           4 * sizeof(uint32_t) },
         { "fs-constant-data", LOONG_ARGUMENT_FS_CONSTANT_OFFSET,
           LOONG_MAX_FS_CONSTANT_DATA },
         { "vs-constant-data", LOONG_ARGUMENT_VS_CONSTANT_OFFSET,
           LOONG_MAX_VS_CONSTANT_DATA },
         { "gs-safe-vs-constant-data", LOONG_ARGUMENT_GS_SAFE_VS_CONSTANT_OFFSET,
           LOONG_MAX_VS_CONSTANT_DATA },
         { "gs-constant-data", LOONG_ARGUMENT_GS_CONSTANT_OFFSET,
           LOONG_MAX_GS_CONSTANT_DATA },
      };
      for (unsigned i = 0; i < ARRAY_SIZE(tables); ++i) {
         CHECK((uint64_t)tables[i].offset + tables[i].bytes <=
                  LOONG_ARGUMENT_REQUIRED_SIZE,
               "every argument table fits inside the required region size");
         for (unsigned j = i + 1; j < ARRAY_SIZE(tables); ++j) {
            const bool disjoint =
               (uint64_t)tables[i].offset + tables[i].bytes <=
                  tables[j].offset ||
               (uint64_t)tables[j].offset + tables[j].bytes <=
                  tables[i].offset;
            if (!disjoint)
               fprintf(stderr, "loong: argument tables %s and %s overlap\n",
                       tables[i].name, tables[j].name);
            CHECK(disjoint, "no two argument tables overlap");
         }
      }
   }

   /* Each constant window also has to be big enough for the limit it is
    * advertised as.  The state tracker reports (size / 4) minus the reserve it
    * lowers into the default uniform space: 4 * MAX_CLIP_PLANES (this driver
    * has no clip planes) and 4 more when there is no fixed point size, which
    * the vertex and geometry stages do not have.  GLSL 1.50 and 3.30 put the
    * geometry minimum at 1024 components and piglit's built-in constants case
    * compiles "uniform float f[gl_MaxGeometryUniformComponents >= 1024 ? 1 :
    * -1]" in every stage, so a 512-component window failed both versions with
    * "array size must be > 0" - the shrink this check exists to prevent. */
   {
      const unsigned clip_plane_reserve = 4 * 8; /* MAX_CLIP_PLANES */
      CHECK(LOONG_MAX_GS_CONSTANT_DATA / 4 - clip_plane_reserve - 4 >= 1024,
            "the geometry constant window meets the GLSL 1.50 minimum");
      CHECK(LOONG_MAX_VS_CONSTANT_DATA / 4 - clip_plane_reserve - 4 >= 1024,
            "the vertex constant window meets the GLSL 1.50 minimum");
      CHECK(LOONG_MAX_FS_CONSTANT_DATA / 4 - 4 >= 1024,
            "the fragment constant window meets the GLSL 1.50 minimum");
   }

   /* The post-pack region audit is the backstop that has to catch a record no
    * per-emitter check inspects.  Measured failure it exists for: a GPIPE
    * (domain 5) protection fault at VA 0x800 - page aligned, below
    * this fixture's mapped ranges - with every
    * per-emitter audit silent. */
   {
      static uint8_t region[LOONG_ARGUMENT_REQUIRED_SIZE];
      char region_error[256] = "";
      uint32_t *record;

      memset(region, 0, sizeof(region));
      CHECK(loong_state_verify_argument_region(region, true, test_space, region_error,
                                               sizeof(region_error)),
            "an all-zero argument region holds no descriptor address");
      record = (uint32_t *)(region + LOONG_ARGUMENT_RESOURCE_DESCRIPTOR_OFFSET);
      record[0] = 0x004b8000u;
      record[1] = 0x0001u; /* 0x1004b8000 */
      CHECK(loong_state_verify_argument_region(region, true, test_space, region_error,
                                               sizeof(region_error)),
            "a resource record at a real GPU VA passes the audit");
      record[0] = 0x00000800u;
      record[1] = 0;
      CHECK(!loong_state_verify_argument_region(region, true, test_space, region_error,
                                                sizeof(region_error)) &&
               strstr(region_error, "fs-resource[0]") != NULL,
            "the region audit rejects the 0x800 base that reached the GPU");

      /* The geometry-stage records live at the GS constant root (0x1ce4) plus
       * a compiler ABI offset, and that span overlaps the vertex constant
       * window.  With no GS bound nothing writes them, so the slot holds a
       * vertex constant and must not be read as an address - measured
       * 2026-10-16 on 72 dEQP-GLES2.functional.shaders.indexing.* cases.
       * With a GS bound the same bytes are a real descriptor and are audited. */
      memset(region, 0, sizeof(region));
      record = (uint32_t *)(region + LOONG_ARGUMENT_GS_CONSTANT_DESCRIPTOR_OFFSET +
                            LCO_ABI_GS_STATS_DESCRIPTOR_OFFSET);
      record[0] = 0x41a00000u; /* float 20.0f, a vertex constant, not an address */
      CHECK(loong_state_verify_argument_region(region, false, test_space, region_error,
                                               sizeof(region_error)),
            "without a geometry stage the gs-stats slot is not an address");
      CHECK(!loong_state_verify_argument_region(region, true, test_space, region_error,
                                                sizeof(region_error)) &&
               strstr(region_error, "gs-stats[0]") != NULL,
            "with a geometry stage the gs-stats slot is audited");
      /*
       * A record with fields but no base.  loong_state_verify_argument_region()
       * reads a zero base as "nothing bound" and lets the draw through, which is
       * right for a slot no shader names - so in the tables where every slot a
       * running stage needs is packed, the zero-table audit is the only thing
       * that can see this shape, and this shape is a fetch at VA 0.
       */
      memset(region, 0, sizeof(region));
      record = (uint32_t *)(region + LOONG_ARGUMENT_RESOURCE_DESCRIPTOR_OFFSET);
      record[0] = 0;
      record[1] = 0x00040000u; /* fields written, address never did */
      {
         const unsigned used[3] = { 0, 1, 0 };

         CHECK(loong_state_audit_zero_tables(region, 1u << 1, false, used) >= 1,
               "a descriptor with fields but no base is reported");
      }
      memset(region, 0, sizeof(region));
   }

   /* The exported address test is what the descriptor packers, the shader
    * roots and the colour/depth bases share: nothing below the VA base and
    * nothing below the resource's own mapping. */
   {
      struct loong_resource live = {0};

      live.bo = (struct loong_bo *)&live; /* only tested for non-NULL */
      live.gpu_address = 0x100000000ull;
      live.alloc_size = 4096;
      CHECK(!loong_descriptor_address_usable(&live, 0x800ull, 16) &&
               loong_descriptor_address_usable(&live, 0x100000000ull, 16) &&
               !loong_descriptor_address_usable(NULL, 0x100000000ull, 16),
            "the shared address test rejects a sub-VA-base GPU address");
      live.gpu_address = 0x4008000;
      CHECK(loong_descriptor_address_usable(&live, live.gpu_address, 0) &&
            loong_descriptor_address_usable(&live, live.gpu_address, 16384) &&
            loong_descriptor_address_usable(&live, live.gpu_address + 4095, 16) &&
            !loong_descriptor_address_usable(&live, live.gpu_address + 4096, 1) &&
            !loong_descriptor_address_usable(&live, live.gpu_address - 1, 1),
            "low GPU address base stays in its own allocation; declared range may exceed resource width");
   }
}

int
main(void)
{
   test_argument_region_abi();
   if (loong_test_failures) {
      fprintf(stderr, "%u loong argument-ABI checks failed\n",
              loong_test_failures);
      return 1;
   }
   printf("loong argument-ABI checks passed\n");
   return 0;
}
