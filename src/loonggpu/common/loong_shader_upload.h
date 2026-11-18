/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#ifndef LOONG_SHADER_UPLOAD_H
#define LOONG_SHADER_UPLOAD_H

#include <stddef.h>
#include <stdint.h>

/* Whole device-alignment pages of mapped, zeroed tail every shader upload
 * keeps beyond the compiled code image.  The LG200 front-end streams
 * instructions ahead of the program counter and does not stop at the last
 * code byte, so a mapping that ends at the image raises an unresolvable
 * protection fault.  One page covers the fetch-ahead. */
#define LOONG_SHADER_FETCH_TAIL_PAGES 1u

struct lco_binary;
struct loong_bo;
struct loong_va;
struct loong_winsys;

struct loong_shader_upload {
   struct loong_bo *bo;
   struct loong_va *va;
   uint64_t gpu_address;
   uint64_t alloc_size;
};

int loong_shader_upload_create(struct loong_winsys *ws,
                               const struct lco_binary *binary,
                               struct loong_shader_upload *upload,
                               char *error, size_t error_size);

/*
 * Same allocation path as loong_shader_upload_create, but for a caller-owned
 * byte blob instead of an lco_binary.  Compute uses it for the 96-byte kernel
 * descriptor (loongvk_kd.h), which the AQL packet's kernel_object points at and
 * which is therefore not shader code.  @data is copied with @data_size bytes
 * and the rest of the aligned allocation is zero-filled, exactly as the code
 * upload pads a short binary.  Alignment comes from the winsys
 * (info->min_alignment), so the returned gpu_address is page aligned.
 */
int loong_shader_upload_create_data(struct loong_winsys *ws, const void *data,
                                    size_t data_size,
                                    struct loong_shader_upload *upload,
                                    char *error, size_t error_size);
void loong_shader_upload_destroy(struct loong_winsys *ws,
                                 struct loong_shader_upload *upload);

#endif
