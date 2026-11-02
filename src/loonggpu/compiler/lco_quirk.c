/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "lco_quirk.h"

struct lco_quirk_info {
   const char *name;
};

static const struct lco_quirk_info lco_quirks[LCO_QUIRK_COUNT] = {
   [LCO_QUIRK_GS_COUNTER_PREFIX_LOSS] = {
      "gs-counter-prefix-loss",
   },
   [LCO_QUIRK_CHECK_DOMAIN_CLASSES] = {
      "check-domain-classes",
   },
   [LCO_QUIRK_LANE_MASK_CLOBBER_SET] = {
      "lane-mask-clobber-set",
   },
   [LCO_QUIRK_NO_DELAY_SLOTS] = {
      "no-delay-slots",
   },
   [LCO_QUIRK_LANE_MASK_WIDTH] = {
      "lane-mask-width",
   },
   [LCO_QUIRK_GS_HW_INSTANCING] = {
      "gs-hardware-instancing",
   },
   [LCO_QUIRK_NEAR_PLANE_COMPLEMENTARITY] = {
      "near-plane-complementarity",
   },
   [LCO_QUIRK_SIO_CHANNEL4] = {
      "sio-channel4",
   },
   [LCO_QUIRK_EXPLICIT_LOD_DERIVATION] = {
      "explicit-lod-derivation",
   },
   [LCO_QUIRK_PJ2_EXEC_MASK_FIELD] = {
      "pj2-exec-mask-field",
   },
};

const char *
lco_quirk_name(enum lco_quirk quirk)
{
   if (quirk < 0 || quirk >= LCO_QUIRK_COUNT)
      return NULL;
   return lco_quirks[quirk].name;
}

void
lco_quirk_print(FILE *out)
{
   if (!out)
      return;
   fprintf(out, "lco target quirks\n");
   for (unsigned q = 0; q < LCO_QUIRK_COUNT; ++q)
      fprintf(out, "  %s\n", lco_quirks[q].name);
}
