/* Copyright 2026 LoongGPU contributors */
/* SPDX-License-Identifier: MIT */

/* Persistent variant cache tests (gallium_review_02 G2-13 / Phase 3 item 5):
 * the canonical key serialization, the self-describing payload codec and its
 * corruption cases, and the driver's hit path - a second program with
 * identical NIR installs the cached machine code without compiling.  Runs on
 * the mock winsys with an in-memory cache ops table, so nothing touches the
 * filesystem. */

#include "loong_context.h"
#include "loong_program.h"
#include "loong_screen.h"
#include "loong_shader_cache.h"
#include "loong_test_mock.h"
#include "loong_test_nir.h"
#include "loonggpu/compiler/lco_alloc.h"
#include "loonggpu/compiler/lco_flags.h"

#include "compiler/nir/nir.h"
#include "util/ralloc.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define TEST_SHADER_CACHE_SLOTS 8

struct test_shader_cache {
   struct {
      uint8_t key[LOONG_SHADER_CACHE_KEY_SIZE];
      void *blob;
      size_t size;
      bool used;
   } slot[TEST_SHADER_CACHE_SLOTS];
   unsigned gets;
   unsigned puts;
};

static struct test_shader_cache test_cache;

static void
test_shader_cache_reset(void)
{
   for (unsigned i = 0; i < TEST_SHADER_CACHE_SLOTS; ++i) {
      free(test_cache.slot[i].blob);
      memset(&test_cache.slot[i], 0, sizeof(test_cache.slot[i]));
   }
   test_cache.gets = 0;
   test_cache.puts = 0;
}

static void *
test_shader_cache_get(void *data, const uint8_t *key, size_t *size)
{
   (void)data;
   test_cache.gets++;
   for (unsigned i = 0; i < TEST_SHADER_CACHE_SLOTS; ++i) {
      if (!test_cache.slot[i].used ||
          memcmp(test_cache.slot[i].key, key, LOONG_SHADER_CACHE_KEY_SIZE))
         continue;
      void *copy = malloc(test_cache.slot[i].size);
      if (!copy)
         return NULL;
      memcpy(copy, test_cache.slot[i].blob, test_cache.slot[i].size);
      *size = test_cache.slot[i].size;
      return copy;
   }
   return NULL;
}

static void
test_shader_cache_put(void *data, const uint8_t *key, const void *blob,
                      size_t size)
{
   (void)data;
   test_cache.puts++;
   for (unsigned i = 0; i < TEST_SHADER_CACHE_SLOTS; ++i) {
      if (test_cache.slot[i].used &&
          memcmp(test_cache.slot[i].key, key, LOONG_SHADER_CACHE_KEY_SIZE))
         continue;
      free(test_cache.slot[i].blob);
      test_cache.slot[i].blob = malloc(size);
      if (!test_cache.slot[i].blob) {
         memset(&test_cache.slot[i], 0, sizeof(test_cache.slot[i]));
         return;
      }
      memcpy(test_cache.slot[i].blob, blob, size);
      test_cache.slot[i].size = size;
      test_cache.slot[i].used = true;
      memcpy(test_cache.slot[i].key, key, LOONG_SHADER_CACHE_KEY_SIZE);
      return;
   }
}

static const struct loong_shader_cache_ops test_cache_ops = {
   .data = NULL,
   .get = test_shader_cache_get,
   .put = test_shader_cache_put,
};

static void
test_persistent_variant_cache(struct pipe_context *ctx,
                              struct pipe_screen *screen)
{
   char error[160] = {0};
   /* Finding G2-13: the persistent LCO variant cache.  Three layers are
    * tested here: the canonical key serialization (the cache key and the
    * payload both stand on it), the payload codec (a corrupt or foreign entry
    * must be a plain miss), and the driver's hit path (a second program with
    * identical NIR must install the cached machine code without compiling).
    * This block runs while the context is still alive: the teardown below
    * destroys it. */
   struct loong_shader_key key_a = {0}, key_b = {0};
   const size_t key_words = loong_shader_key_serialize(&key_a, NULL, 0);
   CHECK(key_words > 0 && key_words < 512,
         "the variant key serializes to a bounded number of words");
   uint32_t words_a[512], words_b[512];
   CHECK(loong_shader_key_serialize(&key_a, words_a, ARRAY_SIZE(words_a)) ==
            key_words,
         "the serialization reports the same size it wrote");
   CHECK(loong_shader_key_serialize(&key_a, words_a, key_words - 1) == 0,
         "a short serialization buffer is refused instead of truncated");
   key_b = key_a;
   CHECK(loong_shader_key_serialize(&key_b, words_b, ARRAY_SIZE(words_b)) ==
            key_words &&
            memcmp(words_a, words_b, key_words * sizeof(words_a[0])) == 0 &&
            loong_shader_key_digest(&key_a) == loong_shader_key_digest(&key_b),
         "equal variant keys serialize to identical bytes");
   struct {
      struct loong_shader_key key;
   } changes[] = {
      {.key = {.flatshade_color = true}},
      {.key = {.sample_mask = 0x3}},
      {.key = {.line_stipple_emu = true, .stipple_offset = {1.0f, 0.0f}}},
      {.key = {.vertex_instance_divisors[3] = 7}},
      {.key = {.sampler_lod = {{.bias = 0.5f}}}},
      {.key = {.shadow_float_mask = 1u}},
      {.key = {.varying_mask = 1ull << 8}},
      {.key = {.consumer_varying_mask = 1ull << 46}},
      {.key = {.consumer_varying_mask_valid = true}},
      {.key = {.codegen_fingerprint = 0x9e3779b9u}},
   };
   bool all_differ = true;
   for (unsigned i = 0; i < ARRAY_SIZE(changes); ++i) {
      if (loong_shader_key_digest(&changes[i].key) ==
          loong_shader_key_digest(&key_a))
         all_differ = false;
   }
   CHECK(all_differ,
         "every key field that changes the program changes the key digest");
   CHECK(loong_shader_key_equal(&key_a, &key_b),
         "the canonical comparison accepts equal keys");
   bool all_unequal = true;
   for (unsigned i = 0; i < ARRAY_SIZE(changes); ++i) {
      if (loong_shader_key_equal(&key_a, &changes[i].key))
         all_unequal = false;
   }
   CHECK(all_unequal,
         "the canonical comparison sees every field the digest sees");
   /* Poison the alignment gap between the boolean and the float array. */
   const size_t pad_begin = offsetof(struct loong_shader_key, stipple_measure) +
                            sizeof(key_b.stipple_measure);
   const size_t pad_end = offsetof(struct loong_shader_key, stipple_offset);
   CHECK(pad_end > pad_begin, "the test key contains a padding gap");
   memset((uint8_t *)&key_b + pad_begin, 0xa5, pad_end - pad_begin);
   CHECK(loong_shader_key_equal(&key_a, &key_b) &&
            loong_shader_key_digest(&key_a) == loong_shader_key_digest(&key_b),
         "padding is immaterial to memory and persistent key equality");

   /* The program digest: two independently built copies of the same NIR
    * agree, and a different program does not. */
   nir_shader *nir_one = build_legacy_color_fs();
   nir_shader *nir_two = build_legacy_color_fs();
   nir_shader *nir_other = build_fs();
   uint8_t digest_one[32], digest_two[32], digest_other[32];
   loong_shader_nir_digest(nir_one, digest_one);
   loong_shader_nir_digest(nir_two, digest_two);
   loong_shader_nir_digest(nir_other, digest_other);
   CHECK(memcmp(digest_one, digest_two, sizeof(digest_one)) == 0 &&
            memcmp(digest_one, digest_other, sizeof(digest_one)) != 0,
         "the NIR digest is stable for the same program and differs otherwise");

   /* The persistent key folds build id, schema, stage, NIR and key. */
   uint8_t cache_key_a[LOONG_SHADER_CACHE_KEY_SIZE];
   uint8_t cache_key_b[LOONG_SHADER_CACHE_KEY_SIZE];
   loong_shader_cache_key(digest_one, MESA_SHADER_FRAGMENT, &key_a,
                          cache_key_a);
   loong_shader_cache_key(digest_one, MESA_SHADER_FRAGMENT, &key_a,
                          cache_key_b);
   CHECK(memcmp(cache_key_a, cache_key_b, sizeof(cache_key_a)) == 0,
         "the persistent cache key is stable for identical inputs");
   loong_shader_cache_key(digest_one, MESA_SHADER_VERTEX, &key_a,
                          cache_key_b);
   CHECK(memcmp(cache_key_a, cache_key_b, sizeof(cache_key_a)) != 0,
         "the persistent cache key separates shader stages");
   loong_shader_cache_key(digest_other, MESA_SHADER_FRAGMENT, &key_a,
                          cache_key_b);
   CHECK(memcmp(cache_key_a, cache_key_b, sizeof(cache_key_a)) != 0,
         "the persistent cache key separates different programs");
   loong_shader_cache_key(digest_one, MESA_SHADER_FRAGMENT,
                          &changes[1].key, cache_key_b);
   CHECK(memcmp(cache_key_a, cache_key_b, sizeof(cache_key_a)) != 0,
         "the persistent cache key separates different variant keys");

   /* A codegen switch changes the emitted code without changing the NIR or
    * the variant key; the LCO fingerprint in the cache key must separate the
    * two compilations (and restore the original key when the switch is gone). */
   const char *saved_switch = getenv("LCO_DAG_SCHEDULE");
   char *saved_copy = saved_switch ? strdup(saved_switch) : NULL;
   setenv("LCO_DAG_SCHEDULE", "0", 1);
   /* The fingerprint is sampled once (ACO reads ACO_DEBUG once, radv hashes
    * its compiler info at device creation); a tool that moves a switch has to
    * ask for a new sample. */
   lco_codegen_fingerprint_relatch();
   uint8_t cache_key_env[LOONG_SHADER_CACHE_KEY_SIZE];
   loong_shader_cache_key(digest_one, MESA_SHADER_FRAGMENT, &key_a,
                          cache_key_env);
   if (saved_copy) {
      setenv("LCO_DAG_SCHEDULE", saved_copy, 1);
      free(saved_copy);
   } else {
      unsetenv("LCO_DAG_SCHEDULE");
   }
   lco_codegen_fingerprint_relatch();
   loong_shader_cache_key(digest_one, MESA_SHADER_FRAGMENT, &key_a,
                          cache_key_b);
   CHECK(memcmp(cache_key_a, cache_key_env, sizeof(cache_key_a)) != 0 &&
            memcmp(cache_key_a, cache_key_b, sizeof(cache_key_a)) == 0,
         "the persistent cache key separates LCO codegen switches");

   /* The same switch has to separate the two keys at the *in-memory* level:
    * the variant list compares only the serialized key, so a key that does not
    * carry the fingerprint would hand a switch flip the other variant's code
    * (the disk key alone cannot help there - no disk lookup happens). */
   const char *keep_switch = getenv("LCO_DAG_SCHEDULE");
   char *keep_copy = keep_switch ? strdup(keep_switch) : NULL;
   const struct loong_shader_key live_a = {
      .codegen_fingerprint = lco_codegen_fingerprint(),
   };
   setenv("LCO_DAG_SCHEDULE", "0", 1);
   lco_codegen_fingerprint_relatch();
   const struct loong_shader_key live_b = {
      .codegen_fingerprint = lco_codegen_fingerprint(),
   };
   if (keep_copy) {
      setenv("LCO_DAG_SCHEDULE", keep_copy, 1);
      free(keep_copy);
   } else {
      unsetenv("LCO_DAG_SCHEDULE");
   }
   lco_codegen_fingerprint_relatch();
   const struct loong_shader_key live_restored = {
      .codegen_fingerprint = lco_codegen_fingerprint(),
   };
   CHECK(live_a.codegen_fingerprint != live_b.codegen_fingerprint &&
            !loong_shader_key_equal(&live_a, &live_b) &&
            loong_shader_key_equal(&live_a, &live_restored),
         "the in-memory variant key carries the LCO codegen fingerprint");
   /* The exact switch the review doubted: LOONGVK_GS_ADD_CLIP_SLOT only
    * changes ABI metadata, so the fingerprint has to see it too (it is an
    * owned LOONGVK_ variable, which is what the fingerprint sweeps). */
   const char *clip_switch = getenv("LOONGVK_GS_ADD_CLIP_SLOT");
   char *clip_copy = clip_switch ? strdup(clip_switch) : NULL;
   const uint32_t clip_before = lco_codegen_fingerprint();
   setenv("LOONGVK_GS_ADD_CLIP_SLOT", "1", 1);
   lco_codegen_fingerprint_relatch();
   const uint32_t clip_after = lco_codegen_fingerprint();
   if (clip_copy) {
      setenv("LOONGVK_GS_ADD_CLIP_SLOT", clip_copy, 1);
      free(clip_copy);
   } else {
      unsetenv("LOONGVK_GS_ADD_CLIP_SLOT");
   }
   lco_codegen_fingerprint_relatch();
   CHECK(clip_before != clip_after &&
            lco_codegen_fingerprint() == clip_before,
         "a metadata-only ABI switch is part of the codegen fingerprint");
   ralloc_free(nir_one);
   ralloc_free(nir_two);
   ralloc_free(nir_other);

   /* Payload codec: round trip, then the damage a disk cache can really
    * produce.  Every one of them must be a miss. */
   uint32_t code[6] = {0x11111111u, 0x22222222u, 0x33333333u,
                       0x44444444u, 0x55555555u, 0x66666666u};
   const struct loong_shader_cache_payload sent = {
      .code = code,
      .code_size = sizeof(code),
      .instruction_count = 3,
      .info = {.target = LCO_LG200_TARGET_INIT, .stage = MESA_SHADER_FRAGMENT,
               .binary_size = sizeof(code),
               .num_sgprs = 12,
               .uses_texture = true},
      .texture_sampler_mask = 0x5,
      .texture_buffer_mask = 0x2,
      .polygon_stipple_sampler = 3,
      .writes_layer = true,
      .layer_from_uniform = true,
      .layer_uniform_offset = 0x1c,
   };
   void *blob = NULL;
   size_t blob_size = 0;
   CHECK(loong_shader_cache_blob_pack(&sent, &blob, &blob_size) && blob &&
            blob_size > sizeof(code),
         "one compiled variant packs into a self-describing blob");
   struct loong_shader_cache_payload got;
   CHECK(blob &&
            loong_shader_cache_blob_unpack(blob, blob_size, &got) &&
            got.code_size == sizeof(code) && got.instruction_count == 3 &&
            memcmp(got.code, code, sizeof(code)) == 0 &&
            lco_target_is_lg200(got.info.target) &&
            got.info.stage == MESA_SHADER_FRAGMENT &&
            got.info.num_sgprs == 12 && got.info.uses_texture &&
            got.texture_sampler_mask == 0x5 &&
            got.texture_buffer_mask == 0x2 &&
            got.polygon_stipple_sampler == 3 && got.writes_layer &&
            got.layer_from_uniform && got.layer_uniform_offset == 0x1c,
         "the packed variant round-trips code and ABI metadata");
   if (blob) {
      uint8_t *copy = malloc(blob_size);
      CHECK(copy != NULL, "allocate a blob copy for the corruption cases");
      if (copy) {
         struct loong_shader_cache_payload bad;
         memcpy(copy, blob, blob_size);
         CHECK(!loong_shader_cache_blob_unpack(copy, blob_size - 4, &bad) &&
                  !loong_shader_cache_blob_unpack(copy, 8, &bad),
               "a truncated cache entry is refused");
         memcpy(copy, blob, blob_size);
         copy[0] ^= 0xff;
         CHECK(!loong_shader_cache_blob_unpack(copy, blob_size, &bad),
               "an entry with the wrong magic is refused");
         memcpy(copy, blob, blob_size);
         copy[sizeof(uint32_t)] ^= 0xff;
         CHECK(!loong_shader_cache_blob_unpack(copy, blob_size, &bad),
               "an entry written by another schema is refused");
         memcpy(copy, blob, blob_size);
         copy[blob_size - 1] ^= 0xff;
         CHECK(!loong_shader_cache_blob_unpack(copy, blob_size, &bad),
               "an entry whose code checksum does not match is refused");
         free(copy);
      }
      uint32_t odd[3] = {1, 2, 3};
      struct loong_shader_cache_payload inconsistent = sent;
      inconsistent.code = odd;
      inconsistent.code_size = sizeof(odd);
      inconsistent.instruction_count = 3;
      void *bad_blob = NULL;
      size_t bad_size = 0;
      CHECK(!loong_shader_cache_blob_pack(&inconsistent, &bad_blob,
                                          &bad_size) &&
               !bad_blob && bad_size == 0,
            "a payload whose instruction count does not match its code is not storable");
      inconsistent = sent;
      inconsistent.info.target.abi_version++;
      CHECK(!loong_shader_cache_blob_pack(&inconsistent, &bad_blob, &bad_size) &&
               !bad_blob && !bad_size,
            "a binary with an incompatible shader ABI is refused");
      free(blob);
   }

   /* Driver hit path: compile one variant, then drive a *fresh* shader
    * state of the same program into the cache.  The second lookup must
    * install the cached code without compiling, and a corrupted entry must
    * fall back to the compiler. */
   struct loong_screen *cache_screen = loong_screen(screen);
   test_shader_cache_reset();
   cache_screen->shader_cache_ops = &test_cache_ops;

   struct pipe_shader_state cache_cso_a = {
      .type = PIPE_SHADER_IR_NIR,
      .ir.nir = build_legacy_color_fs(),
   };
   void *cache_fs_a = ctx->create_fs_state(ctx, &cache_cso_a);
   const struct loong_shader_key cache_variant_key = {0};
   const struct loong_shader_variant *variant_a = NULL;
   /* Failure must leave this shader state available for the same lookup. */
   lco_alloc_accounting(true);
   lco_alloc_fail_after(1);
   enum loong_shader_status status =
      loong_shader_get_variant(cache_fs_a, &cache_variant_key, &variant_a,
                               error, sizeof(error));
   lco_alloc_fail_after(0);
   CHECK(status == LOONG_SHADER_ERROR_OUT_OF_MEMORY && error[0] &&
            !variant_a && lco_alloc_live_blocks() == 0 && !test_cache.puts,
         "LCO host OOM returns an empty variant and releases its allocations");
   lco_alloc_accounting(false);
   CHECK(cache_fs_a &&
            loong_shader_get_variant(cache_fs_a, &cache_variant_key,
                                     &variant_a, error,
                                     sizeof(error)) ==
               LOONG_SHADER_SUCCESS &&
            variant_a && variant_a->binary.code_size > 0,
         "the first program compiles its variant on demand");
   struct loong_shader_variant_stats stats_a, stats_b, stats_c;
   loong_shader_variant_stats_get(cache_fs_a, &stats_a);
   CHECK(stats_a.compiles == 1 && stats_a.disk_misses == 2 &&
            stats_a.disk_stores == 1 && stats_a.disk_bytes_written > 0 &&
            test_cache.puts == 1,
         "the compile is stored into the persistent cache once");

   struct pipe_shader_state cache_cso_b = {
      .type = PIPE_SHADER_IR_NIR,
      .ir.nir = build_legacy_color_fs(),
   };
   void *cache_fs_b = ctx->create_fs_state(ctx, &cache_cso_b);
   const struct loong_shader_variant *variant_b = NULL;
   CHECK(cache_fs_b &&
            loong_shader_get_variant(cache_fs_b, &cache_variant_key,
                                     &variant_b, error,
                                     sizeof(error)) ==
               LOONG_SHADER_SUCCESS &&
            variant_b && variant_b != variant_a,
         "an identical program installs a variant of its own state");
   loong_shader_variant_stats_get(cache_fs_b, &stats_b);
   CHECK(stats_b.compiles == 0 && stats_b.disk_hits == 1 &&
            stats_b.disk_bytes_read > 0 && variant_a && variant_b &&
            variant_a->binary.code_size == variant_b->binary.code_size &&
            variant_a->binary.instruction_count ==
               variant_b->binary.instruction_count &&
            memcmp(variant_a->binary.code, variant_b->binary.code,
                   variant_a->binary.code_size) == 0 &&
            memcmp(&variant_a->binary.info, &variant_b->binary.info,
                   sizeof(variant_a->binary.info)) == 0 &&
            variant_a->texture_sampler_mask == variant_b->texture_sampler_mask,
         "the second program takes the cached machine code without compiling");

   /* Corrupt the stored entry: the next identical program must compile
    * again rather than install anything from the damaged payload. */
   for (unsigned i = 0; i < TEST_SHADER_CACHE_SLOTS; ++i) {
      if (test_cache.slot[i].used && test_cache.slot[i].size > 8)
         ((uint8_t *)test_cache.slot[i].blob)[test_cache.slot[i].size - 1] ^=
            0xff;
   }
   struct pipe_shader_state cache_cso_c = {
      .type = PIPE_SHADER_IR_NIR,
      .ir.nir = build_legacy_color_fs(),
   };
   void *cache_fs_c = ctx->create_fs_state(ctx, &cache_cso_c);
   const struct loong_shader_variant *variant_c = NULL;
   CHECK(cache_fs_c &&
            loong_shader_get_variant(cache_fs_c, &cache_variant_key,
                                     &variant_c, error,
                                     sizeof(error)) ==
               LOONG_SHADER_SUCCESS &&
            variant_c && variant_c->binary.code_size > 0,
         "a corrupt cache entry still yields a working variant");
   CHECK(variant_a && variant_c &&
            variant_a->binary.code_size == variant_c->binary.code_size &&
            memcmp(variant_a->binary.code, variant_c->binary.code,
                   variant_a->binary.code_size) == 0 &&
            memcmp(&variant_a->binary.info, &variant_c->binary.info,
                   sizeof(variant_a->binary.info)) == 0,
         "retry after host OOM matches an independent cold compile");
   loong_shader_variant_stats_get(cache_fs_c, &stats_c);
   CHECK(stats_c.compiles == 1 && stats_c.disk_misses == 1 &&
            stats_c.disk_hits == 0,
         "a corrupt cache entry falls back to compiling");

   cache_screen->shader_cache_ops = NULL;
   if (cache_fs_a)
      ctx->delete_fs_state(ctx, cache_fs_a);
   if (cache_fs_b)
      ctx->delete_fs_state(ctx, cache_fs_b);
   if (cache_fs_c)
      ctx->delete_fs_state(ctx, cache_fs_c);
   test_shader_cache_reset();
}

static void
test_gradient_promotion_key(struct pipe_context *ctx, bool force)
{
   struct pipe_shader_state cso = {
      .type = PIPE_SHADER_IR_NIR,
      .ir.nir = build_texture_fs(0, 7),
   };
   void *state = ctx->create_fs_state(ctx, &cso);
   CHECK(state, "create an implicit-LOD fragment shader");
   if (!state)
      return;

   struct loong_shader_key key = {.native_implicit_sampler_mask = BITFIELD_BIT(0)};
   const struct loong_shader_variant *mixed, *mips, *native, *unused;
   char error[160];
   enum loong_shader_status a =
      loong_shader_get_variant(state, &key, &mixed, error, sizeof(error));
   key.native_implicit_sampler_mask = 0;
   enum loong_shader_status b =
      loong_shader_get_variant(state, &key, &mips, error, sizeof(error));
   key.native_implicit_sampler_mask = BITFIELD_BIT(0) | BITFIELD_BIT(7);
   enum loong_shader_status c =
      loong_shader_get_variant(state, &key, &native, error, sizeof(error));
   key.native_implicit_sampler_mask |= BITFIELD_BIT(1);
   enum loong_shader_status d =
      loong_shader_get_variant(state, &key, &unused, error, sizeof(error));
   CHECK(a == LOONG_SHADER_SUCCESS && b == LOONG_SHADER_SUCCESS &&
            c == LOONG_SHADER_SUCCESS && d == LOONG_SHADER_SUCCESS,
         "compile native, promoted and mixed gradient variants");
   if (a == LOONG_SHADER_SUCCESS && b == LOONG_SHADER_SUCCESS &&
       c == LOONG_SHADER_SUCCESS && d == LOONG_SHADER_SUCCESS) {
      CHECK(native == unused, "ignore bindings unused by the fragment shader");
      if (force)
         CHECK(native == mixed && mixed == mips, "force gradient promotion on both units");
      else
         CHECK(native->binary.code_size < mixed->binary.code_size &&
               mixed->binary.code_size < mips->binary.code_size,
               "each native binding eliminates its gradient preparation");
   }
   ctx->delete_fs_state(ctx, state);
}

int
main(int argc, char **argv)
{
   if (argc > 2 || (argc == 2 && strcmp(argv[1], "forced") &&
                    strcmp(argv[1], "single-level"))) {
      fprintf(stderr, "usage: %s [forced|single-level]\n", argv[0]);
      return 2;
   }
   struct loong_test_env env;
   if (!loong_test_env_init(&env)) {
      fprintf(stderr, "FAIL: create the mock screen and context\n");
      return 1;
   }
   test_shader_cache_reset();
   loong_screen(env.screen)->shader_cache_ops = &test_cache_ops;

   if (argc == 2)
      test_gradient_promotion_key(env.ctx, !strcmp(argv[1], "forced"));
   else
      test_persistent_variant_cache(env.ctx, env.screen);

   loong_screen(env.screen)->shader_cache_ops = NULL;
   test_shader_cache_reset();
   loong_test_env_fini(&env);
   if (loong_test_failures) {
      fprintf(stderr, "%u loong shader-cache checks failed\n",
              loong_test_failures);
      return 1;
   }
   printf("loong shader-cache checks passed\n");
   return 0;
}
