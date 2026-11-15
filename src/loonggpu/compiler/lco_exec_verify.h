/* SPDX-License-Identifier: MIT */
#ifndef LCO_EXEC_VERIFY_H
#define LCO_EXEC_VERIFY_H

#include "lco_cfg.h"

enum lco_failure_reason
lco_verify_exec_ssa(const struct lco_program *program, struct lco_cfg *cfg,
                    char *error, size_t error_size);

enum lco_failure_reason
lco_verify_lane_coverage(const struct lco_program *program, char *error, size_t error_size);

#endif
