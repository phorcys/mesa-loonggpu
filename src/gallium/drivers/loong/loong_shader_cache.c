/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "loong_shader_cache.h"

#include "loong_screen.h"

#include "loonggpu/compiler/lco_flags.h"
#include "compiler/nir/nir_serialize.h"
#include "util/blob.h"
#include "util/disk_cache.h"
#include "util/hash_table.h"
#include "util/mesa-blake3.h"
#include "util/u_memory.h"

#include "git_sha1.h"

#include <stdlib.h>
#include <string.h>

/* The header magic doubles as a format tag: 'L','C','V','1'. */
#define LOONG_SHADER_CACHE_MAGIC UINT32_C(0x3156434c)

/* The payload is exactly header | code.  The header carries the ABI metadata
 * inline (POD, fixed layout for a given schema and driver build - both are
 * part of the cache key, so an entry written by another build can never be
 * read as this layout). */
struct loong_shader_cache_header {
   uint32_t magic;
   uint32_t schema;
   uint32_t header_size;
   uint32_t code_size;          /* bytes */
   uint32_t instruction_count;
   uint32_t info_size;          /* sizeof(struct lco_shader_info) */
   uint32_t code_hash;
   uint32_t info_hash;
   uint32_t texture_sampler_mask;
   uint32_t texture_buffer_mask;
   uint32_t layer_uniform_offset;
   uint32_t polygon_stipple_sampler;
   uint32_t flags;              /* see LOONG_SHADER_CACHE_FLAG_* */
   struct lco_shader_info info;
};

enum {
   LOONG_SHADER_CACHE_FLAG_WRITES_LAYER = 1u << 0,
   LOONG_SHADER_CACHE_FLAG_LAYER_FROM_UNIFORM = 1u << 1,
};

/* One variant of one stage cannot exceed the upload BO bounds; a corrupt
 * header must not be able to request a huge allocation. */
#define LOONG_SHADER_CACHE_MAX_CODE_BYTES (4u * 1024u * 1024u)

/* -------------------------------------------------------------------------
 * The variant key's canonical bytes
 * ------------------------------------------------------------------------- */

/* Concatenate named scalar fields and arrays in schema order. The nested
 * sampler state also has a field-wise representation. Only the final word
 * is padded. */
size_t
loong_shader_key_serialize(const struct loong_shader_key *key,
                           uint32_t *words, size_t max_words)
{
   if (!key)
      return 0;
   uint8_t *dst = (uint8_t *)words;
   size_t bytes = 0;
#define FIELD(value) do {                                                    \
      if (dst) {                                                             \
         if (DIV_ROUND_UP(bytes + sizeof(value), sizeof(*words)) > max_words) \
            return 0;                                                        \
         memcpy(dst + bytes, &(value), sizeof(value));                        \
      }                                                                      \
      bytes += sizeof(value);                                                \
   } while (0)
   FIELD(key->native_implicit_sampler_mask);
   FIELD(key->geometry_pipeline);
   FIELD(key->flatshade_color);
   FIELD(key->polygon_stipple);
   FIELD(key->point_smooth);
   FIELD(key->line_smooth);
   FIELD(key->line_stipple_emu);
   FIELD(key->window_flip_y);
   FIELD(key->stipple_slot);
   FIELD(key->stipple_factor);
   FIELD(key->stipple_pattern);
   FIELD(key->window_half);
   FIELD(key->window_center);
   FIELD(key->stipple_measure);
   FIELD(key->stipple_offset);
   FIELD(key->stipple_smooth);
   FIELD(key->stipple_major);
   FIELD(key->face_rules_keyed);
   FIELD(key->face_always_front);
   FIELD(key->use_linked_varying_masks);
   FIELD(key->consumer_varying_mask_valid);
   FIELD(key->fragment_output_count);
   FIELD(key->fragment_export_formats);
   FIELD(key->fragment_export_channels);
   FIELD(key->fragment_export_untyped);
   FIELD(key->multisample);
   FIELD(key->sample_mask);
   FIELD(key->alpha_to_coverage);
   FIELD(key->alpha_to_one);
   FIELD(key->null_fragment_export);
   FIELD(key->xfb_active);
   FIELD(key->xfb_index_expansion);
   FIELD(key->vertex_components);
   FIELD(key->vertex_instance_divisors);
   FIELD(key->vertex_packed_formats);
   FIELD(key->varying_mask);
   FIELD(key->flat_varying_mask);
   FIELD(key->noperspective_varying_mask);
   FIELD(key->producer_varying_mask);
   FIELD(key->consumer_varying_mask);
   FIELD(key->producer_clip_count);
   FIELD(key->producer_distance_payload);
   FIELD(key->producer_writes_point_size);
   FIELD(key->producer_writes_position_misc);
   for (unsigned i = 0; i < ARRAY_SIZE(key->sampler_lod); ++i) {
      const struct lco_sampler_lod_state *lod = &key->sampler_lod[i];
      FIELD(lod->bias);
      FIELD(lod->min_lod);
      FIELD(lod->max_lod);
      FIELD(lod->last_level_rel);
      FIELD(lod->cube_filter_flags);
      FIELD(lod->mip_filter_none);
      FIELD(lod->fold);
   }
   FIELD(key->shadow_compare);
   FIELD(key->shadow_float_mask);
   FIELD(key->codegen_fingerprint);
#undef FIELD
   const size_t count = DIV_ROUND_UP(bytes, sizeof(*words));
   if (dst)
      memset(dst + bytes, 0, count * sizeof(*words) - bytes);
   return count;
}

_Static_assert(sizeof(struct loong_shader_key) <=
                  LOONG_SHADER_KEY_MAX_WORDS * sizeof(uint32_t),
               "key buffer must fit all named fields");

bool
loong_shader_key_equal(const struct loong_shader_key *a,
                       const struct loong_shader_key *b)
{
   if (!a || !b)
      return false;
   /* Identical object representations are a cheap positive on the draw path. */
   if (!memcmp(a, b, sizeof(*a)))
      return true;
   uint32_t left[LOONG_SHADER_KEY_MAX_WORDS], right[LOONG_SHADER_KEY_MAX_WORDS];
   size_t count = loong_shader_key_serialize(a, left, ARRAY_SIZE(left));
   return count && loong_shader_key_serialize(b, right, ARRAY_SIZE(right)) == count &&
          !memcmp(left, right, count * sizeof(*left));
}

uint64_t
loong_shader_key_digest(const struct loong_shader_key *key)
{
   uint32_t words[LOONG_SHADER_KEY_MAX_WORDS];
   const size_t count =
      loong_shader_key_serialize(key, words, ARRAY_SIZE(words));
   if (!count)
      return 0;

   struct mesa_blake3 ctx;
   _mesa_blake3_init(&ctx);
   _mesa_blake3_update(&ctx, words, count * sizeof(words[0]));
   blake3_hash hash;
   _mesa_blake3_final(&ctx, hash);
   uint64_t digest;
   memcpy(&digest, hash, sizeof(digest));
   return digest;
}

void
loong_shader_nir_digest(const nir_shader *nir, uint8_t out[32])
{
   struct blob blob;
   blob_init(&blob);
   if (nir)
      nir_serialize(&blob, nir, false);
   struct mesa_blake3 ctx;
   _mesa_blake3_init(&ctx);
   _mesa_blake3_update(&ctx, blob.data, blob.size);
   blake3_hash hash;
   _mesa_blake3_final(&ctx, hash);
   memcpy(out, hash, 32);
   blob_finish(&blob);
}

void
loong_shader_cache_key(const uint8_t nir_digest[32],
                       enum mesa_shader_stage stage,
                       const struct loong_shader_key *key,
                       uint8_t out_key[LOONG_SHADER_CACHE_KEY_SIZE])
{
   /* Every input that can change the machine code: the driver build (its
    * compiler and its layout decisions), the payload schema, the stage, the
    * program's unmodified NIR and the full canonical key.  Changing any of
    * them makes old entries unreachable, which is the only safe invalidation
    * for cached machine code. */
   static const char tag[] = "loong-lco-variant";
   const uint32_t schema = LOONG_SHADER_CACHE_SCHEMA;
   const uint32_t stage_word = (uint32_t)stage;

   struct mesa_blake3 ctx;
   _mesa_blake3_init(&ctx);
   _mesa_blake3_update(&ctx, tag, sizeof(tag));
   _mesa_blake3_update(&ctx, MESA_GIT_SHA1, sizeof(MESA_GIT_SHA1));
   _mesa_blake3_update(&ctx, &schema, sizeof(schema));
   const struct lco_target_id target = LCO_LG200_TARGET_INIT;
   const uint32_t profile[] = {
      target.generation, target.revision, target.isa_schema, target.abi_version,
   };
   _mesa_blake3_update(&ctx, profile, sizeof(profile));
   _mesa_blake3_update(&ctx, &stage_word, sizeof(stage_word));
   _mesa_blake3_update(&ctx, nir_digest, 32);
   /* The codegen switches (the LCO_/LOONG_/LOONGVK_ variables) change the
    * emitted machine code without changing the NIR, the variant key or the
    * driver build id.  Folding the fingerprint in makes an environment change
    * unreachable instead of silently reusing a binary compiled with other
    * switches. Registered diagnostics share the entry. Instrumentation that
    * changes exports or stores, and unclassified driver options under the
    * owned prefixes, contribute to the fingerprint in lco_flags.c. */
   const uint32_t codegen_fingerprint = lco_codegen_fingerprint();
   _mesa_blake3_update(&ctx, &codegen_fingerprint,
                       sizeof(codegen_fingerprint));
   uint32_t words[LOONG_SHADER_KEY_MAX_WORDS];
   const size_t count =
      loong_shader_key_serialize(key, words, ARRAY_SIZE(words));
   if (count)
      _mesa_blake3_update(&ctx, words, count * sizeof(words[0]));
   blake3_hash hash;
   _mesa_blake3_final(&ctx, hash);
   memcpy(out_key, hash, LOONG_SHADER_CACHE_KEY_SIZE);
}

/* -------------------------------------------------------------------------
 * Payload blob
 * ------------------------------------------------------------------------- */

bool
loong_shader_cache_blob_pack(const struct loong_shader_cache_payload *payload,
                             void **out_blob, size_t *out_size)
{
   if (out_blob)
      *out_blob = NULL;
   if (out_size)
      *out_size = 0;
   if (!payload || !out_blob || !out_size || !payload->code ||
       !payload->code_size)
      return false;
   /* A variant's code is always a whole number of 8-byte instructions (two
    * dwords each) and the instruction count is what the upload and the
    * statistics use: an entry that disagrees with itself is not storable. */
   if (!lco_target_is_lg200(payload->info.target) ||
       payload->code_size > LOONG_SHADER_CACHE_MAX_CODE_BYTES ||
       payload->code_size % (2 * sizeof(uint32_t)) != 0 ||
       payload->instruction_count !=
          payload->code_size / (2 * sizeof(uint32_t)))
      return false;

   struct loong_shader_cache_header header = {
      .magic = LOONG_SHADER_CACHE_MAGIC,
      .schema = LOONG_SHADER_CACHE_SCHEMA,
      .header_size = sizeof(struct loong_shader_cache_header),
      .code_size = (uint32_t)payload->code_size,
      .instruction_count = payload->instruction_count,
      .info_size = sizeof(struct lco_shader_info),
      .code_hash = _mesa_hash_data(payload->code, payload->code_size),
      .info_hash = _mesa_hash_data(&payload->info, sizeof(payload->info)),
      .texture_sampler_mask = payload->texture_sampler_mask,
      .texture_buffer_mask = payload->texture_buffer_mask,
      .layer_uniform_offset = payload->layer_uniform_offset,
      .polygon_stipple_sampler = payload->polygon_stipple_sampler,
      .flags = (payload->writes_layer
                   ? LOONG_SHADER_CACHE_FLAG_WRITES_LAYER : 0) |
               (payload->layer_from_uniform
                   ? LOONG_SHADER_CACHE_FLAG_LAYER_FROM_UNIFORM : 0),
      .info = payload->info,
   };
   const size_t size = sizeof(header) + payload->code_size;
   void *blob = malloc(size);
   if (!blob)
      return false;
   memcpy(blob, &header, sizeof(header));
   memcpy((uint8_t *)blob + sizeof(header), payload->code, payload->code_size);
   *out_blob = blob;
   *out_size = size;
   return true;
}

bool
loong_shader_cache_blob_unpack(const void *blob, size_t size,
                               struct loong_shader_cache_payload *out)
{
   if (!out)
      return false;
   memset(out, 0, sizeof(*out));
   if (!blob || size < sizeof(struct loong_shader_cache_header))
      return false;

   struct loong_shader_cache_header header;
   memcpy(&header, blob, sizeof(header));
   if (header.magic != LOONG_SHADER_CACHE_MAGIC ||
       header.schema != LOONG_SHADER_CACHE_SCHEMA ||
       header.header_size != sizeof(struct loong_shader_cache_header) ||
       !lco_target_is_lg200(header.info.target) ||
       header.info_size != sizeof(struct lco_shader_info) ||
       header.code_size == 0 ||
       header.code_size > LOONG_SHADER_CACHE_MAX_CODE_BYTES ||
       header.code_size % (2 * sizeof(uint32_t)) != 0 ||
       header.instruction_count !=
          header.code_size / (2 * sizeof(uint32_t)) ||
       size != sizeof(header) + (size_t)header.code_size ||
       (header.polygon_stipple_sampler > LOONG_MAX_TEXTURE_BINDINGS &&
        header.polygon_stipple_sampler != UINT8_MAX) ||
       header.layer_uniform_offset > 0xffffu ||
       (header.flags & ~(LOONG_SHADER_CACHE_FLAG_WRITES_LAYER |
                         LOONG_SHADER_CACHE_FLAG_LAYER_FROM_UNIFORM)) != 0)
      return false;

   const uint32_t *code =
      (const uint32_t *)((const uint8_t *)blob + sizeof(header));
   if (_mesa_hash_data(code, header.code_size) != header.code_hash)
      return false;
   if (_mesa_hash_data(&header.info, sizeof(header.info)) != header.info_hash)
      return false;

   out->code = code;
   out->code_size = header.code_size;
   out->instruction_count = header.instruction_count;
   out->info = header.info;
   out->texture_sampler_mask = header.texture_sampler_mask;
   out->texture_buffer_mask = header.texture_buffer_mask;
   out->polygon_stipple_sampler = (uint8_t)header.polygon_stipple_sampler;
   out->writes_layer =
      (header.flags & LOONG_SHADER_CACHE_FLAG_WRITES_LAYER) != 0;
   out->layer_from_uniform =
      (header.flags & LOONG_SHADER_CACHE_FLAG_LAYER_FROM_UNIFORM) != 0;
   out->layer_uniform_offset = header.layer_uniform_offset;
   return true;
}

/* -------------------------------------------------------------------------
 * Screen cache access
 * ------------------------------------------------------------------------- */

static void *
cache_get(struct loong_screen *screen, const uint8_t *key, size_t *size)
{
   if (screen->shader_cache_ops) {
      const struct loong_shader_cache_ops *ops = screen->shader_cache_ops;
      return ops->get(ops->data, key, size);
   }
   if (!screen->disk_shader_cache)
      return NULL;
   return disk_cache_get(screen->disk_shader_cache, *(const cache_key *)key,
                         size);
}

static void
cache_put(struct loong_screen *screen, const uint8_t *key, const void *blob,
          size_t size)
{
   if (screen->shader_cache_ops) {
      const struct loong_shader_cache_ops *ops = screen->shader_cache_ops;
      ops->put(ops->data, key, blob, size);
      return;
   }
   if (!screen->disk_shader_cache)
      return;
   disk_cache_put(screen->disk_shader_cache, *(const cache_key *)key, blob,
                  size, NULL);
}

bool
loong_shader_cache_load(struct loong_screen *screen,
                        const uint8_t nir_digest[32],
                        enum mesa_shader_stage stage,
                        const struct loong_shader_key *key,
                        struct loong_shader_cache_payload *out,
                        size_t *out_bytes)
{
   if (out_bytes)
      *out_bytes = 0;
   if (!screen || !nir_digest || !key || !out)
      return false;
   if (!screen->shader_cache_ops && !screen->disk_shader_cache)
      return false;

   uint8_t cache_key_bytes[LOONG_SHADER_CACHE_KEY_SIZE];
   loong_shader_cache_key(nir_digest, stage, key, cache_key_bytes);

   size_t size = 0;
   void *blob = cache_get(screen, cache_key_bytes, &size);
   if (!blob)
      return false;

   struct loong_shader_cache_payload payload;
   const bool ok = loong_shader_cache_blob_unpack(blob, size, &payload);

   /* The payload points into the cache blob, so take a copy the variant can own
    * (the variant frees its code through lco_binary_finish) *before* releasing
    * the blob. */
   uint32_t *code = NULL;
   if (ok) {
      code = calloc(1, payload.code_size);
      if (code)
         memcpy(code, payload.code, payload.code_size);
   }
   free(blob);
   if (!ok || !code)
      return false;
   payload.code = code;
   payload.code_owned = code;
   *out = payload;
   if (out_bytes)
      *out_bytes = size;
   return true;
}

void
loong_shader_cache_store(struct loong_screen *screen,
                         const uint8_t nir_digest[32],
                         enum mesa_shader_stage stage,
                         const struct loong_shader_key *key,
                         const struct loong_shader_cache_payload *payload,
                         size_t *out_bytes)
{
   if (out_bytes)
      *out_bytes = 0;
   if (!screen || !nir_digest || !key || !payload)
      return;
   if (!screen->shader_cache_ops && !screen->disk_shader_cache)
      return;

   uint8_t cache_key_bytes[LOONG_SHADER_CACHE_KEY_SIZE];
   loong_shader_cache_key(nir_digest, stage, key, cache_key_bytes);

   void *blob = NULL;
   size_t size = 0;
   if (!loong_shader_cache_blob_pack(payload, &blob, &size))
      return;
   cache_put(screen, cache_key_bytes, blob, size);
   free(blob);
   if (out_bytes)
      *out_bytes = size;
}
