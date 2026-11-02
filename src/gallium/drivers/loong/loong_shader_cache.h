/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#ifndef LOONG_SHADER_CACHE_H
#define LOONG_SHADER_CACHE_H

#include "loong_program.h"
#include "loonggpu/compiler/lco_shader_info.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

struct loong_screen;
struct nir_shader;

/* Persistent LCO variant cache.
 *
 * The in-memory variant list is per shader state and dies with it, so every
 * process (and every new program object) pays the full NIR specialization and
 * LCO compile again.  The cold compile is what shows up as shader stutter, and
 * it is what this cache removes; it is not a steady-state draw win.
 *
 * Three pieces, each testable without a GPU:
 *  1. a canonical (padding-free) serialization of the variant key and a digest
 *     that covers every field the in-memory comparison reads;
 *  2. a self-describing, checksummed payload for one compiled variant
 *    (machine code + the lco_shader_info + the driver metadata derived from
 *     NIR), validated on load so a truncated/foreign/corrupt entry is a plain
 *     miss that falls back to compiling;
 *  3. the cache-key construction, which folds the driver build id, the shader
 *     stage, the program's NIR digest, the schema revision, the LCO codegen
 *     fingerprint (the LCO_/LOONG_/LOONGVK_ switches) and the key bytes, so a
 *     rebuild of the compiler, a layout change or a codegen switch can never
 *     reuse old machine code.
 *
 * The entry is keyed by the *unmodified* NIR of the program plus the variant
 * key: everything the compile consumes is a function of those two inputs (the
 * driver's specialization passes are deterministic, and the key carries the
 * alignment/format/state inputs they read). */

/* Bump whenever the payload layout, the key serialization or the meaning of a
 * cached field changes.  Part of the cache key, so old entries become
 * unreachable instead of being misread. */
#define LOONG_SHADER_CACHE_SCHEMA 5u

/* Size of the blake3 key the disk cache uses. */
#define LOONG_SHADER_CACHE_KEY_SIZE 32

/* Comfortably above the key's word count (the struct is ~300 words): the
 * sizing call is what the driver and the unit test use, so a key that outgrows
 * this buffer is caught as a 0 return instead of a silent truncation. */
#define LOONG_SHADER_KEY_MAX_WORDS 512

/* Canonical bytes of the variant key: the struct's own image, word aligned.
 * Writes at most @max_words 32-bit words and returns the word count the key
 * needs; 0 when @words is NULL (a sizing call) or when @max_words is too
 * small.  There is exactly one representation of a key (see the comment on the
 * definition), so this and loong_shader_key_equal() cannot disagree. */
size_t loong_shader_key_serialize(const struct loong_shader_key *key,
                                  uint32_t *words, size_t max_words);

/* Canonical key equality.  Uses the same serialized words as the disk cache;
 * keep this the only in-memory comparison so new fields cannot be missed. */
bool loong_shader_key_equal(const struct loong_shader_key *a,
                            const struct loong_shader_key *b);

/* 64-bit digest of the canonical key bytes (blake3 of the serialized words,
 * folded to 64 bits).  Diagnostic/oracle use: the persistent cache uses the
 * full blake3 key, this digest is what a unit test can compare cheaply. */
uint64_t loong_shader_key_digest(const struct loong_shader_key *key);

/* One compiled variant, ready to be stored or freshly loaded. */
struct loong_shader_cache_payload {
   const uint32_t *code;         /* in: machine code bytes */
   size_t code_size;             /* in: byte size of @code */
   uint32_t instruction_count;   /* in */
   struct lco_shader_info info;  /* in: ABI metadata of the compiled stage */
   uint32_t texture_sampler_mask;
   uint32_t texture_buffer_mask;
   uint8_t polygon_stipple_sampler;
   bool writes_layer;
   bool layer_from_uniform;
   uint32_t layer_uniform_offset;
   /* out: owned by the caller (`free`), set by blob_unpack. */
   uint32_t *code_owned;
};

/* Serialize one payload into a malloc'ed blob (`free`).  Returns false when the
 * payload is inconsistent (odd code size, instruction count not matching the
 * code size, or code_size==0) or on allocation failure. */
bool loong_shader_cache_blob_pack(const struct loong_shader_cache_payload *payload,
                                  void **out_blob, size_t *out_size);

/* Parse a blob produced by blob_pack.  Returns false - leaving @out zeroed -
 * for anything that does not validate: wrong magic, wrong schema or header
 * size, code size not a whole number of 8-byte instructions, code size beyond
 * the blob, a checksum mismatch, or an impossible metadata range.  The caller
 * then falls back to compiling, which is the only safe response to an entry
 * that may have been written by another build or damaged on disk. */
bool loong_shader_cache_blob_unpack(const void *blob, size_t size,
                                    struct loong_shader_cache_payload *out);

/* Test/embedding hook: when set, the driver uses these instead of the Mesa
 * disk cache, so the hit path can be exercised without touching the
 * filesystem.  @key is LOONG_SHADER_CACHE_KEY_SIZE bytes. */
struct loong_shader_cache_ops {
   void *data;
   void *(*get)(void *data, const uint8_t *key, size_t *size);
   void (*put)(void *data, const uint8_t *key, const void *blob, size_t size);
};

/* Build the persistent cache key for (driver build, stage, NIR digest, key).
 * @nir_digest is the 32-byte blake3 of the serialized unmodified NIR. */
void loong_shader_cache_key(const uint8_t nir_digest[32],
                            enum mesa_shader_stage stage,
                            const struct loong_shader_key *key,
                            uint8_t out_key[LOONG_SHADER_CACHE_KEY_SIZE]);

/* The 32-byte digest of a program's unmodified NIR (see
 * loong_shader_state.nir_digest). */
void loong_shader_nir_digest(const nir_shader *nir, uint8_t out[32]);

/* Look up and validate one cached variant for @shader/@key.  Returns a payload
 * whose code_owned must be released by the caller (`free`); false on any miss,
 * including a cache that is absent, a corrupt entry, or an entry whose key
 * digest disagrees.  Counters are updated by the caller. */
bool loong_shader_cache_load(struct loong_screen *screen,
                             const uint8_t nir_digest[32],
                             enum mesa_shader_stage stage,
                             const struct loong_shader_key *key,
                             struct loong_shader_cache_payload *out,
                             size_t *out_bytes);

/* Store one compiled variant.  Silently does nothing when the screen has no
 * cache or the payload does not validate. */
void loong_shader_cache_store(struct loong_screen *screen,
                              const uint8_t nir_digest[32],
                              enum mesa_shader_stage stage,
                              const struct loong_shader_key *key,
                              const struct loong_shader_cache_payload *payload,
                              size_t *out_bytes);

#endif /* LOONG_SHADER_CACHE_H */
