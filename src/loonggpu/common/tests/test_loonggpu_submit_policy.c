/* SPDX-License-Identifier: MIT */
/* Actual common ownership/capture; only the DRM edge is deterministic.
 * The input F is already published, so WAIT_PENDING is not the counterexample. */
#define LOONGGPU_TEST_WITH_HAZARD
int submit_fixture_main(void);
#include "test_loonggpu_submit.c"

static unsigned cases;
static void pair(enum loonggpu_submit_sync_policy policy, unsigned a_access,
                 unsigned b_access, bool same_view, bool explicit_edge)
{
   struct loonggpu_winsys *ws = make_submit_ws();
   struct loonggpu_bo *bo = loonggpu_winsys_bo_create(ws, 32768, 0);
   uint64_t a = bind_bo(ws, bo, 0);
   uint64_t b = same_view ? a : bind_bo(ws, bo, 16384);
   struct loonggpu_resource_view va = view(ws, a), vb = view(ws, b);
   va.access = a_access; vb.access = b_access;
   uint32_t input;
   assert(!loonggpu_drm_syncobj_create(ws->fd, &input));
   syncs[input].published = true;
   struct drm_loonggpu_sync f = {.handle=input};
   struct loonggpu_job *first, *second;
   /* One winsys instance carries one policy; the second submission below
    * must not silently switch contracts. */
   assert(!loonggpu_winsys_submit(ws, 1, policy,
                                  NULL, 0, &f, 1, NULL, 0, &va, 1, &first));
   assert(exec_input_count == 1 && captured_exec_inputs[0].handle == input);
   struct drm_loonggpu_sync dep = {.handle=first->done};
   assert(!loonggpu_winsys_submit(ws, 2, policy, NULL, 0,
                                  explicit_edge ? &dep : NULL, explicit_edge,
                                  NULL, 0, &vb, 1, &second));
   bool ordered = explicit_edge || (policy == LOONGGPU_SUBMIT_IMPLICIT &&
      ((a_access | b_access) & LOONGGPU_RESOURCE_ACCESS_WRITE));
   assert(exec_input_count == (unsigned)ordered);
   if (ordered) assert(captured_exec_inputs[0].handle == first->done);
   assert(!syncs[input].payload && !syncs[first->done].payload);
   /* Drop every caller BO/VA owner; both submissions must keep their backing. */
   loonggpu_winsys_va_free_token(ws,a,1,va.token);
   if (!same_view) loonggpu_winsys_va_free_token(ws,b,1,vb.token);
   loonggpu_winsys_bo_destroy(ws,bo);
   assert(!closes && bo->resource_references == 2);
   if (!ordered) {
      /* B can finish before the external producer releases F. No B->A edge. */
      signal_job(second->done,1,0);
      assert(!wait_retired_result(second,2000000000));
      assert(!syncs[input].payload && wait_result(first,0) == -ETIME);
      assert(!closes && bo->resource_references == 1);
   }
   syncs[input].payload = 1;
   signal_job(first->done,1,0);
   assert(!wait_retired_result(first,2000000000));
   if (ordered) {
      signal_job(second->done,1,0);
      assert(!wait_retired_result(second,2000000000));
   }
   assert(closes == 1 && unmaps == (same_view ? 1u : 2u));
   uint64_t reuse = loonggpu_winsys_va_alloc(ws,1);
   assert(reuse == a && loonggpu_winsys_va_token(ws,reuse) != va.token);
   loonggpu_winsys_va_free(ws,reuse,1);
   loonggpu_job_destroy(first); loonggpu_job_destroy(second);
   loonggpu_drm_syncobj_destroy(ws->fd,input);
   loonggpu_winsys_destroy(ws);
   cases++;
}

static void mapping_dependencies(void)
{
   struct loonggpu_winsys *ws = make_submit_ws();
   struct loonggpu_bo *bo = loonggpu_winsys_bo_create(ws,32768,0);
   uint64_t alias = bind_bo(ws,bo,16384);
   uint64_t addr = loonggpu_winsys_va_alloc(ws,1);
   struct loonggpu_resource_view va = view(ws,addr), vb = view(ws,alias);
   struct loonggpu_job *map, *exec, *peer, *unmap;
   assert(!loonggpu_winsys_bind_submit(ws,bo,0,va,NULL,0,NULL,0,&map));
   assert(!loonggpu_winsys_submit(ws,1,LOONGGPU_SUBMIT_EXPLICIT,
      NULL,0,NULL,0,NULL,0,&va,1,&exec));
   assert(exec_input_count == 1 && captured_exec_inputs[0].handle == map->done);
   assert(!loonggpu_winsys_submit(ws,2,LOONGGPU_SUBMIT_EXPLICIT,
      NULL,0,NULL,0,NULL,0,&vb,1,&peer));
   assert(!exec_input_count); /* MAP changes a different VA, not the BO's bytes. */
   assert(!loonggpu_winsys_bind_submit(ws,NULL,0,va,NULL,0,NULL,0,&unmap));
   assert(bind_input_count == 2);
   bool got_map=false, got_exec=false;
   for (unsigned i=0;i<bind_input_count;i++) {
      got_map |= captured_bind_inputs[i].handle == map->done;
      got_exec |= captured_bind_inputs[i].handle == exec->done;
      assert(captured_bind_inputs[i].handle != peer->done);
   }
   assert(got_map && got_exec);
   signal_job(peer->done,1,0); assert(!wait_retired_result(peer,2000000000));
   signal_job(map->done,1,0); assert(!wait_retired_result(map,2000000000));
   signal_job(exec->done,1,0); assert(!wait_retired_result(exec,2000000000));
   signal_job(unmap->done,1,0); assert(!wait_retired_result(unmap,2000000000));
   loonggpu_winsys_va_free_token(ws,addr,1,va.token);
   loonggpu_winsys_va_free_token(ws,alias,1,vb.token);
   loonggpu_winsys_bo_destroy(ws,bo);
   loonggpu_job_destroy(peer); loonggpu_job_destroy(map);
   loonggpu_job_destroy(exec); loonggpu_job_destroy(unmap);
   loonggpu_winsys_destroy(ws);
   cases++;
}

static void explicit_rejections_and_failure(void)
{
   struct loonggpu_winsys *ws = make_submit_ws();
   struct loonggpu_bo *bo = loonggpu_winsys_bo_create(ws,16384,0);
   uint64_t addr = bind_bo(ws,bo,0);
   struct loonggpu_resource_view va = view(ws,addr);
   struct loonggpu_job *job = (void *)1;
   unsigned before = next_sync;
   assert(loonggpu_winsys_submit(ws,1,(enum loonggpu_submit_sync_policy)99,
      NULL,0,NULL,0,NULL,0,&va,1,&job) == -EINVAL);
   assert(!job && next_sync == before && !ws->resources);
   struct loonggpu_cpu_lease *lease;
   assert(!loonggpu_winsys_bo_cpu_access_begin(ws,bo,0,4,
      LOONGGPU_CPU_ACCESS_WRITE,0,&lease));
   assert(loonggpu_winsys_submit(ws,1,LOONGGPU_SUBMIT_EXPLICIT,
      NULL,0,NULL,0,NULL,0,&va,1,&job) == -EBUSY);
   assert(!job && !bo->resource_references);
   assert(!loonggpu_winsys_bo_cpu_access_end(lease));
   assert(!loonggpu_winsys_submit(ws,1,LOONGGPU_SUBMIT_EXPLICIT,
      NULL,0,NULL,0,NULL,0,&va,1,&job));
   loonggpu_winsys_va_free_token(ws,addr,1,va.token);
   loonggpu_winsys_bo_destroy(ws,bo);
   signal_job(job->done,-EIO,0);
   assert(wait_result(job,2000000000) == -EIO);
   loonggpu_job_destroy(job);
   assert(!closes && !unmaps && ws->resources && bo->resource_references == 1);
   loonggpu_winsys_destroy(ws); /* File/VM teardown remains the last owner. */
   cases++;
}


/* A winsys instance is fixed to the first policy that submits successfully. */
static void policy_latch(void)
{
   struct loonggpu_winsys *ws = make_submit_ws();
   struct loonggpu_bo *bo = loonggpu_winsys_bo_create(ws, 32768, 0);
   uint64_t va_addr = bind_bo(ws, bo, 0);
   struct loonggpu_resource_view va = view(ws, va_addr);
   struct loonggpu_job *job = NULL;
   assert(!loonggpu_winsys_submit(ws, 1, LOONGGPU_SUBMIT_EXPLICIT,
                                  NULL, 0, NULL, 0, NULL, 0, &va, 1, &job));
   signal_job(job->done, 1, 0);
   assert(!wait_retired_result(job, 2000000000));
   loonggpu_job_destroy(job);
   job = NULL;
   assert(loonggpu_winsys_submit(ws, 1, LOONGGPU_SUBMIT_IMPLICIT,
                                 NULL, 0, NULL, 0, NULL, 0, &va, 1, &job) == -EINVAL);
   assert(!job && !loonggpu_winsys_error(ws));
   /* The same instance still accepts its own contract. */
   assert(!loonggpu_winsys_submit(ws, 1, LOONGGPU_SUBMIT_EXPLICIT,
                                  NULL, 0, NULL, 0, NULL, 0, &va, 1, &job));
   signal_job(job->done, 1, 0);
   assert(!wait_retired_result(job, 2000000000));
   loonggpu_job_destroy(job);
   loonggpu_winsys_va_free_token(ws, va_addr, 1, va.token);
   loonggpu_winsys_bo_destroy(ws, bo);
   loonggpu_winsys_destroy(ws);

   ws = make_submit_ws();
   bo = loonggpu_winsys_bo_create(ws, 32768, 0);
   va_addr = bind_bo(ws, bo, 0);
   va = view(ws, va_addr);
   assert(!loonggpu_winsys_submit(ws, 1, LOONGGPU_SUBMIT_IMPLICIT,
                                  NULL, 0, NULL, 0, NULL, 0, &va, 1, &job));
   signal_job(job->done, 1, 0);
   assert(!wait_retired_result(job, 2000000000));
   loonggpu_job_destroy(job);
   job = NULL;
   assert(loonggpu_winsys_submit(ws, 1, LOONGGPU_SUBMIT_EXPLICIT,
                                 NULL, 0, NULL, 0, NULL, 0, &va, 1, &job) == -EINVAL);
   assert(!job);
   loonggpu_winsys_va_free_token(ws, va_addr, 1, va.token);
   loonggpu_winsys_bo_destroy(ws, bo);
   loonggpu_winsys_destroy(ws);
   cases++;
   puts("PASS policy latch: one sync contract per winsys, the other frontend's submission is refused");
}

/*
 * IMPLICIT hazard scanning cannot see a producer outside the VM: a foreign
 * input plus a write that collides with an outstanding submission is the R03
 * cycle, so it is refused.  A producer the winsys tracks is an ordered edge
 * and stays accepted; so does a write with no external input at all.
 */
static void implicit_cycle(void)
{
   struct loonggpu_winsys *ws = make_submit_ws();
   struct loonggpu_bo *bo = loonggpu_winsys_bo_create(ws, 32768, 0);
   /* The cycle needs a resource shared outside the VM: an outside producer can
    * only be blocking on a BO that someone outside this VM holds. */
   bo->external_users = true;
   uint64_t a = bind_bo(ws, bo, 0), b = bind_bo(ws, bo, 16384);
   struct loonggpu_resource_view va = view(ws, a);
   va.access = LOONGGPU_RESOURCE_ACCESS_WRITE;
   va.offset = 0;
   va.size = 4096;
   struct loonggpu_job *first = NULL;
   assert(!loonggpu_winsys_submit(ws, 1, LOONGGPU_SUBMIT_IMPLICIT,
                                  NULL, 0, NULL, 0, NULL, 0, &va, 1, &first));
   uint32_t foreign;
   assert(!loonggpu_drm_syncobj_create(ws->fd, &foreign));
   syncs[foreign].published = true;
   struct drm_loonggpu_sync external = {.handle = foreign};
   struct loonggpu_resource_view vb = view(ws, b);
   vb.access = LOONGGPU_RESOURCE_ACCESS_WRITE;
   vb.offset = 2048;
   vb.size = 4096;
   struct loonggpu_job *rejected = (void *)1;
   assert(loonggpu_winsys_submit(ws, 2, LOONGGPU_SUBMIT_IMPLICIT, NULL, 0,
                                 &external, 1, NULL, 0, &vb, 1, &rejected) == -EDEADLK);
   assert(!rejected);
   /* The bytes do not overlap the outstanding write, so no hazard and no
    * cycle: a foreign input alone must not be refused. */
   struct loonggpu_resource_view vc = view(ws, b);
   vc.access = LOONGGPU_RESOURCE_ACCESS_WRITE;
   vc.offset = 8192;
   vc.size = 4096;
   struct loonggpu_job *disjoint = NULL;
   assert(!loonggpu_winsys_submit(ws, 2, LOONGGPU_SUBMIT_IMPLICIT, NULL, 0,
                                  &external, 1, NULL, 0, &vc, 1, &disjoint));
   /* Tracked producer: same conflict, but ordered, so it is accepted. */
   struct drm_loonggpu_sync internal = {.handle = first->done};
   struct loonggpu_job *second = NULL;
   assert(!loonggpu_winsys_submit(ws, 2, LOONGGPU_SUBMIT_IMPLICIT, NULL, 0,
                                  &internal, 1, NULL, 0, &vb, 1, &second));
   /* No external input: the hazard scan is enough. */
   struct loonggpu_job *third = NULL;
   assert(!loonggpu_winsys_submit(ws, 2, LOONGGPU_SUBMIT_IMPLICIT, NULL, 0,
                                  NULL, 0, NULL, 0, &vb, 1, &third));
   syncs[foreign].payload = 1;
   signal_job(first->done, 1, 0);
   assert(!wait_retired_result(first, 2000000000));
   signal_job(second->done, 1, 0);
   assert(!wait_retired_result(second, 2000000000));
   signal_job(third->done, 1, 0);
   assert(!wait_retired_result(third, 2000000000));
   signal_job(disjoint->done, 1, 0);
   assert(!wait_retired_result(disjoint, 2000000000));
   loonggpu_job_destroy(first); loonggpu_job_destroy(second); loonggpu_job_destroy(third);
   loonggpu_job_destroy(disjoint);
   loonggpu_winsys_va_free_token(ws, a, 1, va.token);
   loonggpu_winsys_va_free_token(ws, b, 1, vb.token);
   loonggpu_winsys_bo_destroy(ws, bo);
   loonggpu_winsys_destroy(ws);
   cases++;
   puts("PASS implicit cycle: foreign producer plus colliding write refused, tracked producer and plain write accepted");
}
int main(void)
{
   alarm(30);
   for (unsigned policy=0;policy<2;policy++)
      for (unsigned a=1;a<=2;a++)
         for (unsigned b=1;b<=2;b++)
            for (unsigned same=0;same<2;same++)
               for (unsigned explicit_edge=0;explicit_edge<2;explicit_edge++)
                  pair(policy,a,b,same,explicit_edge);
   mapping_dependencies();
   explicit_rejections_and_failure();
   policy_latch();
   implicit_cycle();
   printf("PASS: %u policy, alias, explicit-edge, lifetime and failure cases\n",cases);
   return 0;
}
