/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#ifndef LCO_QUIRK_H
#define LCO_QUIRK_H

#include <stdio.h>

/* Hardware behaviours LG200 imposes that the opcode model cannot express, and
 * what this backend does about each.  lco_opcodes.py owns per-instruction facts
 * (encoding, groups, wait/clobber classes); this owns target behaviours, and is
 * the single home for the question "why is there a special case here".
 *
 * Nothing branches on a quirk id; the code that carries the behaviour stays
 * where the behaviour is and points here.  LCO_DUMP_FLAGS prints the table. */
enum lco_quirk {
   /* A layer-writing geometry shader under the counter-keyed emit recipe loses
    * a fixed eight-record prefix (two degenerate primitives): the rotating
    * SIO1 window overwrites the oldest records before the rasterizer takes
    * them.  lco_nir_preprocess.c injects two leading degenerate primitives and
    * adds 8 to vertices_out; LOONG_GS_NO_PREFIX disables it. */
   LCO_QUIRK_GS_COUNTER_PREFIX_LOSS,
   /* A check waits on whole pending classes selected by four domain bits:
    * bit0 scalar/kernel, bit1 vector read, bit2 vector write, bit3 shared.  The
    * pack-time default stays the conservative 0xf; the wait placement pass
    * narrows a retained check to the classes it saw (LCO_LEGACY_CHECKS
    * restores 0xf).  LOONG_CHECK_DOMAIN is the separate pack-time quirk. */
   LCO_QUIRK_CHECK_DOMAIN_CLASSES,
   /* The set of accesses that clobber p0-p3 is narrower than "any memory
    * access": the masks stay live across flat/atomic/shared/sampler and are
    * redefined at buffer accesses.  The generated lane_mask_clobber class
    * carries that; the two wider sets stay behind LOONG_MASK_HAZARD_SAMPLES /
    * LOONG_MASK_HAZARD_FLAT. */
   LCO_QUIRK_LANE_MASK_CLOBBER_SET,
   /* No branch delay slot and no fixed N NOPs after a branch; this backend
    * therefore has no NOP/delay pass. */
   LCO_QUIRK_NO_DELAY_SLOTS,
   /* A lane mask is one 32-bit word, one bit per lane, so 32 is the
    * architectural wave size and a 33rd lane has no representation. */
   LCO_QUIRK_LANE_MASK_WIDTH,
   /* Geometry instancing runs in hardware (GEOMETRY_STAGE_CONFIG.Invocations
    * plus the input invocation id), which is the default; the software unroll
    * is behind LOONG_GS_SW_INVOC_UNROLL. */
   LCO_QUIRK_GS_HW_INSTANCING,
   /* The synthetic near-plane channel and the user clip/cull distance groups
    * are complementary: shifting the distance payload fixes geometry pipelines
    * but breaks some vertex-only cases, and the geometry input layout does not
    * follow the shift.  The driver-side shift is on by default;
    * LOONGVK_NO_NEAR_PAYLOAD_SHIFT turns it off. */
   LCO_QUIRK_NEAR_PLANE_COMPLEMENTARITY,
   /* The SIO channel-4 field (X0_12) is shape-dependent; the eight-clip-
    * distance geometry shape takes a different value (132 rather than 16).
    * The field is left as packed until the quantity is identified. */
   LCO_QUIRK_SIO_CHANNEL4,
   /* The hardware derives a texture LOD from the synthetic footprint of the
    * explicit-LOD rewrite (textureLod to textureGrad) and can drift to the last
    * mip; the driver caps the sampler maxLod at the shader's largest constant
    * LOD, which is a no-op for every explicit-LOD level. */
   LCO_QUIRK_EXPLICIT_LOD_DERIVATION,
   /* PJ2 is the per-instruction mask selector over p0..p3: PJ2=k gates the
    * instruction by pK, the selected mask is an absolute lane set, a compare
    * can write a mask register and a branch can read one.  The IR carries the
    * selector (struct lco_instr.pj2) and the packer encodes it per layout;
    * selection leaves it 0 (p0). */
   LCO_QUIRK_PJ2_EXEC_MASK_FIELD,
   LCO_QUIRK_COUNT,
};

const char *lco_quirk_name(enum lco_quirk quirk);
void lco_quirk_print(FILE *out);

#endif
