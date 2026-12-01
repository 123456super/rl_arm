/* Thin loops over the installed MuJoCo kernel; no physics or distance changes. */
#include <mujoco/mujoco.h>

int rr_mujoco_version(void) { return mj_version(); }

void rr_distances_f32(const mjModel* model, mjData* data,
                      const int* first, const int* second, int count,
                      double cutoff, float* output) {
  for (int i = 0; i < count; ++i)
    output[i] = (float)mj_geomDistance(model, data, first[i], second[i], cutoff, 0);
}

void rr_distances_f64(const mjModel* model, mjData* data,
                      const int* first, const int* second, int count,
                      double cutoff, double* output) {
  for (int i = 0; i < count; ++i)
    output[i] = mj_geomDistance(model, data, first[i], second[i], cutoff, 0);
}
