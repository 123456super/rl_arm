/* Thin loops over the installed MuJoCo kernel; no physics or distance changes. */
#include <mujoco/mujoco.h>
#include <math.h>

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

/* Round every pair to float32 BEFORE reducing, just like the matrix path. */
void rr_min_columns_f32(const mjModel* model, mjData* data,
                       const int* first, const int* second, int count,
                       int columns, double cutoff, float* output) {
  for (int j = 0; j < columns; ++j) output[j] = INFINITY;
  for (int i = 0; i < count; ++i) {
    float value = (float)mj_geomDistance(model, data, first[i], second[i], cutoff, 0);
    int j = i % columns;
    if (isnan(value) || value <= output[j]) output[j] = value;
  }
}

void rr_closest_f64(const mjModel* model, mjData* data,
                    const int* first, const int* second, int count,
                    double cutoff, double* distances, double* fromto) {
  for (int i = 0; i < count; ++i)
    distances[i] = mj_geomDistance(model, data, first[i], second[i], cutoff, fromto + 6*i);
}
