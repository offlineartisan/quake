#ifndef CPP_UTILS_GEOMETRY_H
#define CPP_UTILS_GEOMETRY_H

#include <common.h>
#include <faiss/utils/distances.h>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

#define NUM_X_VALUES 1001

#define STOP 1.0e-8
#define TINY 1.0e-30
#define CRP_CHECK(cond, msg)  ((void)0)

using torch::Tensor;
using std::vector;

inline double incomplete_beta_table[NUM_X_VALUES];
inline double x_values[NUM_X_VALUES];

inline void subtract_arrays(const float *array_a, const float *array_b, float *result, int dimension) {
    for (int i = 0; i < dimension; i++) {
        result[i] = array_a[i] - array_b[i];
    }
}

inline void add_arrays(const float *array_a, const float *array_b, float *result, int dimension) {
    for (int i = 0; i < dimension; i++) {
        result[i] = array_a[i] + array_b[i];
    }
}

inline void multiply_array_by_constant(const float *array, float constant, float *result, int dimension) {
    for (int i = 0; i < dimension; i++) {
        result[i] = array[i] * constant;
    }
}

inline void divide_array_by_constant(const float *array, float constant, float *result, int dimension) {
    for (int i = 0; i < dimension; i++) {
        result[i] = array[i] / constant;
    }
}

namespace quake_geom_detail {

#if defined(__AVX2__)
inline float hsum256_ps(__m256 v) {
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 sum = _mm_add_ps(lo, hi);
    sum = _mm_add_ps(sum, _mm_movehl_ps(sum, sum));
    sum = _mm_add_ss(sum, _mm_movehdup_ps(sum));
    return _mm_cvtss_f32(sum);
}

inline __m256 fmadd256_ps(__m256 a, __m256 b, __m256 c) {
#if defined(__FMA__)
    return _mm256_fmadd_ps(a, b, c);
#else
    return _mm256_add_ps(_mm256_mul_ps(a, b), c);
#endif
}
#endif

inline void fused_boundary_euclidean(const float *q, const float *c0, const float *cj,
                                     int dim, float &v_norm_sq, float &cj_norm_sq, float &dot_qv) {
    int i = 0;
#if defined(__AVX2__)
    __m256 vn0 = _mm256_setzero_ps();
    __m256 vn1 = _mm256_setzero_ps();
    __m256 cn0 = _mm256_setzero_ps();
    __m256 cn1 = _mm256_setzero_ps();
    __m256 dq0 = _mm256_setzero_ps();
    __m256 dq1 = _mm256_setzero_ps();

    for (; i + 16 <= dim; i += 16) {
        __m256 cj0 = _mm256_loadu_ps(cj + i);
        __m256 cj1 = _mm256_loadu_ps(cj + i + 8);
        __m256 v0 = _mm256_sub_ps(cj0, _mm256_loadu_ps(c0 + i));
        __m256 v1 = _mm256_sub_ps(cj1, _mm256_loadu_ps(c0 + i + 8));
        vn0 = fmadd256_ps(v0, v0, vn0);
        vn1 = fmadd256_ps(v1, v1, vn1);
        cn0 = fmadd256_ps(cj0, cj0, cn0);
        cn1 = fmadd256_ps(cj1, cj1, cn1);
        dq0 = fmadd256_ps(_mm256_loadu_ps(q + i), v0, dq0);
        dq1 = fmadd256_ps(_mm256_loadu_ps(q + i + 8), v1, dq1);
    }

    __m256 vn = _mm256_add_ps(vn0, vn1);
    __m256 cn = _mm256_add_ps(cn0, cn1);
    __m256 dq = _mm256_add_ps(dq0, dq1);

    for (; i + 8 <= dim; i += 8) {
        __m256 cjv = _mm256_loadu_ps(cj + i);
        __m256 vv = _mm256_sub_ps(cjv, _mm256_loadu_ps(c0 + i));
        vn = fmadd256_ps(vv, vv, vn);
        cn = fmadd256_ps(cjv, cjv, cn);
        dq = fmadd256_ps(_mm256_loadu_ps(q + i), vv, dq);
    }

    float vn_s = hsum256_ps(vn);
    float cn_s = hsum256_ps(cn);
    float dq_s = hsum256_ps(dq);
#else
    float vn0 = 0.0f, vn1 = 0.0f, vn2 = 0.0f, vn3 = 0.0f;
    float cn0 = 0.0f, cn1 = 0.0f, cn2 = 0.0f, cn3 = 0.0f;
    float dq0 = 0.0f, dq1 = 0.0f, dq2 = 0.0f, dq3 = 0.0f;
    for (; i + 4 <= dim; i += 4) {
        float c0_0 = cj[i], c0_1 = cj[i + 1], c0_2 = cj[i + 2], c0_3 = cj[i + 3];
        float v0 = c0_0 - c0[i];
        float v1 = c0_1 - c0[i + 1];
        float v2 = c0_2 - c0[i + 2];
        float v3 = c0_3 - c0[i + 3];
        vn0 += v0 * v0; vn1 += v1 * v1; vn2 += v2 * v2; vn3 += v3 * v3;
        cn0 += c0_0 * c0_0; cn1 += c0_1 * c0_1; cn2 += c0_2 * c0_2; cn3 += c0_3 * c0_3;
        dq0 += q[i] * v0; dq1 += q[i + 1] * v1; dq2 += q[i + 2] * v2; dq3 += q[i + 3] * v3;
    }
    float vn_s = (vn0 + vn1) + (vn2 + vn3);
    float cn_s = (cn0 + cn1) + (cn2 + cn3);
    float dq_s = (dq0 + dq1) + (dq2 + dq3);
#endif
    for (; i < dim; ++i) {
        float cji = cj[i];
        float vi = cji - c0[i];
        vn_s += vi * vi;
        cn_s += cji * cji;
        dq_s += q[i] * vi;
    }
    v_norm_sq = vn_s;
    cj_norm_sq = cn_s;
    dot_qv = dq_s;
}

inline void fused_boundary_spherical(const float *q, const float *c0, const float *cj,
                                     int dim, float &v_norm_sq, float &dot_qv) {
    int i = 0;
#if defined(__AVX2__)
    __m256 vn0 = _mm256_setzero_ps();
    __m256 vn1 = _mm256_setzero_ps();
    __m256 dq0 = _mm256_setzero_ps();
    __m256 dq1 = _mm256_setzero_ps();

    for (; i + 16 <= dim; i += 16) {
        __m256 v0 = _mm256_sub_ps(_mm256_loadu_ps(cj + i), _mm256_loadu_ps(c0 + i));
        __m256 v1 = _mm256_sub_ps(_mm256_loadu_ps(cj + i + 8), _mm256_loadu_ps(c0 + i + 8));
        vn0 = fmadd256_ps(v0, v0, vn0);
        vn1 = fmadd256_ps(v1, v1, vn1);
        dq0 = fmadd256_ps(_mm256_loadu_ps(q + i), v0, dq0);
        dq1 = fmadd256_ps(_mm256_loadu_ps(q + i + 8), v1, dq1);
    }

    __m256 vn = _mm256_add_ps(vn0, vn1);
    __m256 dq = _mm256_add_ps(dq0, dq1);

    for (; i + 8 <= dim; i += 8) {
        __m256 vv = _mm256_sub_ps(_mm256_loadu_ps(cj + i), _mm256_loadu_ps(c0 + i));
        vn = fmadd256_ps(vv, vv, vn);
        dq = fmadd256_ps(_mm256_loadu_ps(q + i), vv, dq);
    }

    float vn_s = hsum256_ps(vn);
    float dq_s = hsum256_ps(dq);
#else
    float vn0 = 0.0f, vn1 = 0.0f, vn2 = 0.0f, vn3 = 0.0f;
    float dq0 = 0.0f, dq1 = 0.0f, dq2 = 0.0f, dq3 = 0.0f;
    for (; i + 4 <= dim; i += 4) {
        float v0 = cj[i] - c0[i];
        float v1 = cj[i + 1] - c0[i + 1];
        float v2 = cj[i + 2] - c0[i + 2];
        float v3 = cj[i + 3] - c0[i + 3];
        vn0 += v0 * v0; vn1 += v1 * v1; vn2 += v2 * v2; vn3 += v3 * v3;
        dq0 += q[i] * v0; dq1 += q[i + 1] * v1; dq2 += q[i + 2] * v2; dq3 += q[i + 3] * v3;
    }
    float vn_s = (vn0 + vn1) + (vn2 + vn3);
    float dq_s = (dq0 + dq1) + (dq2 + dq3);
#endif
    for (; i < dim; ++i) {
        float vi = cj[i] - c0[i];
        vn_s += vi * vi;
        dq_s += q[i] * vi;
    }
    v_norm_sq = vn_s;
    dot_qv = dq_s;
}

} // namespace quake_geom_detail

inline float compute_norm(const float *array, int dimension) {
    int i = 0;
#if defined(__AVX2__)
    __m256 s0 = _mm256_setzero_ps();
    __m256 s1 = _mm256_setzero_ps();
    __m256 s2 = _mm256_setzero_ps();
    __m256 s3 = _mm256_setzero_ps();
    for (; i + 32 <= dimension; i += 32) {
        __m256 a0 = _mm256_loadu_ps(array + i);
        __m256 a1 = _mm256_loadu_ps(array + i + 8);
        __m256 a2 = _mm256_loadu_ps(array + i + 16);
        __m256 a3 = _mm256_loadu_ps(array + i + 24);
        s0 = quake_geom_detail::fmadd256_ps(a0, a0, s0);
        s1 = quake_geom_detail::fmadd256_ps(a1, a1, s1);
        s2 = quake_geom_detail::fmadd256_ps(a2, a2, s2);
        s3 = quake_geom_detail::fmadd256_ps(a3, a3, s3);
    }
    __m256 s = _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3));
    for (; i + 8 <= dimension; i += 8) {
        __m256 a = _mm256_loadu_ps(array + i);
        s = quake_geom_detail::fmadd256_ps(a, a, s);
    }
    float sum = quake_geom_detail::hsum256_ps(s);
#else
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (; i + 4 <= dimension; i += 4) {
        s0 += array[i] * array[i];
        s1 += array[i + 1] * array[i + 1];
        s2 += array[i + 2] * array[i + 2];
        s3 += array[i + 3] * array[i + 3];
    }
    float sum = (s0 + s1) + (s2 + s3);
#endif
    for (; i < dimension; i++) {
        sum += array[i] * array[i];
    }
    return std::sqrt(sum);
}

inline void print_array(const float *array, int dimension) {
    for (int i = 0; i < dimension; i++) {
        std::cout << array[i] << " ";
    }
    std::cout << std::endl << std::endl;
}

inline double incomplete_beta(double a, double b, double x) {
    if (x < 0.0 || x > 1.0) return 1.0 / 0.0;

    /*The continued fraction converges nicely for x < (a+1)/(a+b+2)*/
    if (x > (a + 1.0) / (a + b + 2.0)) {
        return (1.0 - incomplete_beta(b, a, 1.0 - x)); /*Use the fact that beta is symmetrical.*/
    }

    /*Find the first part before the continued fraction.*/
    const double lbeta_ab = lgamma(a) + lgamma(b) - lgamma(a + b);
    const double front = exp(log(x) * a + log(1.0 - x) * b - lbeta_ab) / a;

    /*Use Lentz's algorithm to evaluate the continued fraction.*/
    double f = 1.0, c = 1.0, d = 0.0;

    int i, m;
    for (i = 0; i <= 200; ++i) {
        m = i / 2;

        double numerator;
        if (i == 0) {
            numerator = 1.0; /*First numerator is 1.0.*/
        } else if (i % 2 == 0) {
            numerator = (m * (b - m) * x) / ((a + 2.0 * m - 1.0) * (a + 2.0 * m)); /*Even term.*/
        } else {
            numerator = -((a + m) * (a + b + m) * x) / ((a + 2.0 * m) * (a + 2.0 * m + 1)); /*Odd term.*/
        }

        /*Do an iteration of Lentz's algorithm.*/
        d = 1.0 + numerator * d;
        if (fabs(d) < TINY) d = TINY;
        d = 1.0 / d;

        c = 1.0 + numerator / c;
        if (fabs(c) < TINY) c = TINY;

        const double cd = c * d;
        f *= cd;

        /*Check for stop.*/
        if (fabs(1.0 - cd) < STOP) {
            return front * (f - 1.0);
        }
    }

    return 1.0 / 0.0; /*Needed more loops, did not converge.*/
}

inline void initialize_incomplete_beta_table(int d) {
    // Initialize x_values
    double dx = 1.0 / (NUM_X_VALUES - 1);
    for (int i = 0; i < NUM_X_VALUES; i++) {
        x_values[i] = i * dx;
    }

    // Calculate parameters a and b for the incomplete beta function
    double a = (d + 1.0) / 2.0;
    double b = 0.5;

    // Precompute incomplete_beta_table
    for (int i = 0; i < NUM_X_VALUES; i++) {
        double x = x_values[i];
        incomplete_beta_table[i] = incomplete_beta(a, b, x);
    }
}

inline double incomplete_beta_lookup(double x, int d) {
    static bool incomplete_beta_table_initialized = false;
    if (!incomplete_beta_table_initialized) {
        initialize_incomplete_beta_table(d);
        incomplete_beta_table_initialized = true;
    }

    // Ensure x is within [0, 1]
    x = std::max(0.0, std::min(1.0, x));

    // Calculate index in the lookup table
    double scaled_x = x * (NUM_X_VALUES - 1);
    int x_index = static_cast<int>(scaled_x);

    // Prevent out of bounds
    x_index = std::max(0, std::min(NUM_X_VALUES - 2, x_index));

    // Option 1: Perform linear interpolation between the two nearest points
    double y1 = incomplete_beta_table[x_index];
    double y2 = incomplete_beta_table[x_index + 1];

    double dx = 1.0 / (NUM_X_VALUES - 1);
    double x1 = x_index * dx;

    double y = y1 + (x - x1) * (y2 - y1) / dx;

    return y;

    // Option 2: Perform nearest neighbor interpolation
    // return incomplete_beta_table[x_index];
}

inline double log_hypersphere_volume(double radius, int dimension) {
    double term1 = (dimension / 2.0) * std::log(M_PI);
    double term2 = std::lgamma(dimension / 2.0 + 1.0);
    double term3 = dimension * std::log(radius);
    double log_volume = term1 - term2 + term3;
    return log_volume;
}


inline std::vector<float>
compute_boundary_distances(const Tensor&               query,
                           std::vector<float*>&        centroids,
                           bool                        euclidean)
{
    std::vector<float> dist(centroids.size(), 0.0f);
    if (centroids.size() <= 1) {
        return dist;
    }

    const int   dim = query.size(0);
    const float* q  = query.data_ptr<float>();
    const float* c0 = centroids[0];
    const float c0_norm_sq = (euclidean && c0 != nullptr)
        ? faiss::fvec_inner_product(c0, c0, dim)
        : 0.0f;

    for (std::size_t j = 1; j < centroids.size(); ++j) {
        const float* cj = centroids[j];

        if (cj == nullptr) {
            if (euclidean) {
                dist[j] = std::numeric_limits<float>::infinity();
            } else {
                dist[j] = M_PI_2;  // max distance on unit sphere
            }
            continue;
        }

        if (euclidean) {
            /* plane distance d = |q·v − b| / ||v|| ,  b = ½(||cj||²−||c0||²) */
            float v_norm_sq = 0.0f;
            float cj_norm_sq = 0.0f;
            float dot_qv = 0.0f;
            quake_geom_detail::fused_boundary_euclidean(q, c0, cj, dim, v_norm_sq, cj_norm_sq, dot_qv);
            float v_norm = std::sqrt(v_norm_sq);
            float b = 0.5f * (cj_norm_sq - c0_norm_sq);
            dist[j] = std::fabs(dot_qv - b) / (v_norm + 1e-12f);
        } else {
            float v_norm_sq = 0.0f;
            float dot_qv = 0.0f;
            quake_geom_detail::fused_boundary_spherical(q, c0, cj, dim, v_norm_sq, dot_qv);
            float v_norm = std::sqrt(v_norm_sq);
            float s = std::fabs(dot_qv / v_norm);
            s = std::clamp(s, 0.0f, 1.0f);
            dist[j] = std::asin(s);                      // 0–π/2
        }
    }
    return dist;   // dist[0] = 0 by construction
}

inline double hyperspherical_cap_volume(double radius, double boundary_distance, int d, bool use_precomputed = true, bool euclidean = true) {


    if (euclidean) {

        // Ensure boundary distance is non-negative double
        boundary_distance = std::max(0.0, boundary_distance);

        // If boundary is outside or on the query radius, the cap volume is 0
        if (boundary_distance >= radius) return 0.0;

        // Calculate x for incomplete beta function
        double x = sqrt(1.0 - (boundary_distance / radius) * (boundary_distance / radius));
        x = std::clamp(x, 0.0, 1.0); // Clamp x to [0, 1]

        // Incomplete Beta parameters
        double a = 0.5 * (d + 1.0);
        double b = 0.5;
        double I = use_precomputed
            ? incomplete_beta_lookup(x, d)
            : incomplete_beta(a, b, x);

        return std::clamp(0.5 * I, 0.0, 0.5);
    } else {
        // spherical / IP -----------------------------------------------------------------
        double theta_q = radius;          // query cap angle (rad)
        double delta   = boundary_distance;      // distance to bisector (rad)

        /* 1. trivial cases ------------------------------------------------------------ */
        if (delta >= theta_q)                    return 0.0;                 // cap entirely in c0
        if (theta_q >= M_PI_2 - delta)           return 1.0;                 // cap entirely in cj

        /* 2. general case: Lee & Kim (2014) cases 9–10 -------------------------------- */
        double t = std::tan(delta) / std::tan(theta_q);   // 0 ≤ t < 1
        t = std::clamp(t, 0.0, 1.0);                      // numerical safety

        double alpha = std::acos(t);                      // 0 < α < π/2
        double x     = std::sin(alpha) * std::sin(alpha); // 0 < x < 1

        double a = 0.5 * (d - 1);
        double b = 0.5;

        double Ix = incomplete_beta(a, b, x);             // regularised
        return 0.5 * Ix;                                  // leakage fraction


        // double log_inc_beta = std::log(incomplete_beta((d - 1) / 2.0, 0.5, std::sin(radius / 2.0) * std::sin(radius / 2.0)));
        // double log_inc_beta_boundary = std::log(incomplete_beta((d - 1) / 2.0, 0.5, std::sin((radius - boundary_distance) / 2.0) * std::sin(radius - boundary_distance) / 2.0));
        // double log_cap_volume = std::log(0.5) + log_inc_beta - log_inc_beta_boundary;
        // return std::exp(log_cap_volume);
    }
}

inline std::vector<float>
compute_recall_profile(const std::vector<float>& boundary_distances,
                       float query_radius,
                       int   dimension,
                       std::vector<int64_t> partition_sizes = {}, // Unused in these models
                       bool  use_precomputed = true,
                       bool  euclidean       = true) // Unused in these models
{
    const int m = static_cast<int>(boundary_distances.size());
    const float eps = 1e-9f;

    if (!euclidean) {
        query_radius = std::acos(query_radius); // Convert to angle in radians for spherical model
    }

    // --- Edge Cases ---
    if (m <= 1) {
        if (m == 1) return {1.0f}; // Only the central partition exists
        return {}; // No partitions defined
    }
    if (query_radius <= eps) {
        std::vector<float> p(m, 0.0f);
        p[0] = 1.0f; // Query point is exactly at origin, must be in partition 0
        return p;
    }

    // Compute raw cap volumes
    std::vector<float> raw_vols(m, 0.0f);
    for (int j = 1; j < m; ++j) {
        raw_vols[j] = hyperspherical_cap_volume(query_radius, boundary_distances[j], dimension, use_precomputed, euclidean);
    }

    float P0 = 0.0f;                       // Root cell probability
    std::vector<float> P_prime(m, 0.0f); // Intermediate neighbor probabilities (k>=1)
    float P_prime_sum = 0.0f;              // Sum of P_prime[k] for k>=1

    std::vector<float> norm_vols = raw_vols; // Copy raw vols
    float S1_for_norm = 0.0f;
    for (int j = 1; j < m; ++j) S1_for_norm += norm_vols[j];

    // S1_for_norm = 1.0;

    if (S1_for_norm > eps) {
        for (int j = 1; j < m; ++j) norm_vols[j] /= S1_for_norm;
    } else {
        for (int j = 1; j < m; ++j) norm_vols[j] = 0.0f;
    }

    P0 = 1.0f;
    for (int j = 1; j < m; ++j) P0 *= (1.0f - norm_vols[j]); // Survival probability of the root cell
    P0 = std::clamp(P0, 0.0f, 1.0f);

    for (int k = 1; k < m; ++k) {
        P_prime[k] = norm_vols[k];
        P_prime_sum += P_prime[k];
    }
    // Ensure P_prime is non-negative
    for (int k = 1; k < m; ++k) P_prime[k] = std::max(0.0f, P_prime[k]);

    // normalize probs
    std::vector<float> probs(m, 0.0f);
    probs[0] = P0;

    // for (int k = 1; k < m; ++k) {
    //     if (P_prime_sum > eps) {
    //         probs[k] = norm_vols[k];
    //     } else {
    //         probs[k] = 0.0f; // If sum is negligible, set to zero
    //     }
    // }
    //
    // // normalize probabilities
    // float S = 0.0f;
    // for (int k = 0; k < m; ++k) S += probs[k];
    // if (S > eps) {
    //     for (int k = 0; k < m; ++k) {
    //         probs[k] /= S;
    //     }
    // } else {
    //     // If S is zero, all probabilities remain zero
    //     for (int k = 0; k < m; ++k) {
    //         probs[k] = 0.0f;
    //     }
    // }

    float target = 1.0f - P0;
    // Ensure target probability for neighbors is valid [0, 1]
    target = std::clamp(target, 0.0f, 1.0f);

    if (target > eps && P_prime_sum > eps) {
        float scale = target / P_prime_sum;
        for (int k = 1; k < m; ++k) {
            // Ensure final probability is non-negative
            probs[k] = std::max(0.0f, P_prime[k] * scale);
        }


        // Strict renormalization to ensure sum is exactly 1
        float current_sum_k = 0.0f;
        for (int k = 1; k < m; ++k) current_sum_k += probs[k];

        if (current_sum_k > eps) { // Avoid division by zero if sum is negligible
            float final_scale = target / current_sum_k;
            // Check if scale is finite (handles target=0 case correctly)
            if (std::isfinite(final_scale)) {
                for (int k = 1; k < m; ++k) {
                    probs[k] *= final_scale;
                    // Final clamp for safety
                    probs[k] = std::max(0.0f, probs[k]);
                }
            } else if (target <= eps) {
                // If target is zero, all neighbor probs should be zero
                for (int k = 1; k < m; ++k) probs[k] = 0.0f;
            }
        } else if (target <= eps) {
            // If target is zero and calculated sum is zero, ensure all are zero
            for (int k = 1; k < m; ++k) probs[k] = 0.0f;
        }
    }

    // if the cluster_sizes are given, scale probs by the size of the cluster and renormalize. this is a rudimentary density estimation
    if (partition_sizes.size() > 0) {
        for (int k = 0; k < m; ++k) {
            if (partition_sizes[k] > 0) {
                probs[k] *= static_cast<float>(partition_sizes[k]);
            }
        }
    }

    // renormalize the probabilities to sum to 1
    float S = 0.0f;
    for (int k = 0; k < m; ++k) S += probs[k];
    if (S > eps) {
        for (int k = 0; k < m; ++k) {
            probs[k] /= S;
        }
    } else {
        // If S is zero, all probabilities remain zero
        for (int k = 0; k < m; ++k) {
            probs[k] = 0.0f;
        }
    }

    return probs;
}

inline std::vector<float>
compute_recall_profile_auncel(
    const std::vector<float>& boundary_distances,
    float                     query_radius,
    int                       K_neighbors,
    float                     a,
    float                     b
) {
    const size_t L = boundary_distances.size();

    // 1) Spherical-cap "angle" terms
    std::vector<float> cap_terms(L, 0.0f);
    if (query_radius > 1e-9f) {
        for (size_t j = 0; j < L; ++j) {
            float r = boundary_distances[j] / query_radius;
            r = std::clamp(r, -1.0f, 1.0f);
            cap_terms[j] = (r >= 1.0f ? 0.0f : std::acos(r));
        }
    }

    // 2) Calculate phi_values for each stage
    std::vector<float> phi_values(L + 1);
    float running_U_sum = std::accumulate(cap_terms.begin(), cap_terms.end(), 0.0f);

    for (size_t i = 0; i <= L; ++i) {
        float denominator = b - a * running_U_sum;
        if (denominator <= 1e-9f) {
            phi_values[i] = std::numeric_limits<float>::max();
        } else {
            phi_values[i] = 1.0f / denominator;
        }
        phi_values[i] = std::max(1.0f, phi_values[i]); // Ensure phi >= 1

        if (i < L) {
            running_U_sum -= cap_terms[i];
        }
    }

    // 3) Calculate cumulative recall based on phi_values
    std::vector<float> cumulative_recalls(L + 1, 0.0f);
    for (size_t i = 0; i <= L; ++i) {
        float current_phi = phi_values[i];
        float j_star = 0.0f;

        if (K_neighbors > 0) {
            if (current_phi == std::numeric_limits<float>::max()) {
                j_star = 0.0f;
            } else if (current_phi > 1e-9f) {
                j_star = std::floor((float)K_neighbors / current_phi);
                j_star = std::min(std::max(0.0f, j_star), (float)K_neighbors);
            }
        }

        float error_i = 1.0f; // Default error if K_neighbors is 0 or no items found
        if (K_neighbors > 0) {
            error_i = 1.0f - j_star / (float)K_neighbors;
        }
        cumulative_recalls[i] = std::clamp(1.0f - error_i, 0.0f, 1.0f);
    }

    // 4) Calculate per-stage incremental recall
    std::vector<float> recall_profile(L + 1, 0.0f);
    if (!cumulative_recalls.empty()) {
        recall_profile[0] = cumulative_recalls[0];
        for (size_t i = 1; i <= L; ++i) {
            recall_profile[i] = cumulative_recalls[i] - cumulative_recalls[i-1];
            recall_profile[i] = std::max(0.0f, recall_profile[i]);
        }
    }

    // 5) Normalize the profile to sum to 1
    float S = std::accumulate(recall_profile.begin(), recall_profile.end(), 0.0f);
    if (S > 1e-9f) {
        for (auto &v : recall_profile) {
            v /= S;
        }
    }
    // If S is 0 (e.g., K_neighbors=0 or zero predicted recall), profile remains all zeros.

    return recall_profile;
}

#endif // CPP_UTILS_GEOMETRY_H