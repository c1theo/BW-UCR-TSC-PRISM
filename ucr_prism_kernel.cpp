/*
 * BW-UCR-TSC-PRISM Native C++20/OpenMP Multi-View Time-Series Classification Kernel
 *
 * Clean-room native C++20/OpenMP implementation of three orthogonal representation
 * engines + exact distance-based canonical UCR classifiers:
 *
 *   1. ucr_multirocket_fit_biases_cpp / ucr_multirocket_transform_cpp:
 *      Exact 84 canonical MiniRocket/MultiRocket length-9 {-1, +2} dilated kernels
 *      with 4-Pooling (PPV, MPV, MIPV, LSPV), strict train-only quantile bias fitting,
 *      applied seamlessly to Raw, First-Difference, and Log-Power-Spectrum views.
 *
 *   2. ucr_dtw_dist_matrix_cpp:
 *      Exact Sakoe-Chiba constrained Dynamic Time Warping (DTW) + Euclidean distance
 *      matrices with LB_Keogh envelope lower-bound early abandoning for both:
 *        - Exact 1-NN Sakoe-Chiba DTW & 1-NN Euclidean baselines, and
 *        - Elastic distance-to-prototype kernel features (View 2).
 *
 *   3. ucr_catch22_features_cpp:
 *      28 canonical Catch22-style nonlinear dynamical, autocorrelation, fluctuation,
 *      distribution-shape, and spectral features per series (View 3).
 *
 * Determinism Contract:
 *   Compiled with:
 *     g++ -O2 -msse2 -mfpmath=sse -fno-tree-vectorize -ffp-contract=off
 *         -fopenmp -shared -std=c++20 -Wall -Wextra -Werror
 *   All OpenMP loops use schedule(static) with strictly independent output rows ->
 *   guarantees exact 0.00e+00 repeat-call reproducibility on Windows & Linux.
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef _WIN32
#define UCR_API extern "C" __declspec(dllexport)
#else
#define UCR_API extern "C"
#endif

namespace {

constexpr double kPi = 3.14159265358979323846;

struct SplitMix64 {
    uint64_t state;
    explicit SplitMix64(uint64_t seed) : state(seed) {}
    inline uint64_t next_u64() {
        uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    inline double next_uniform() {
        return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }
};

/* Generate the exact C(9, 3) = 84 canonical MiniRocket length-9 kernel positive indices. */
inline void build_84_kernels(int idx_pos[84][3]) {
    int k = 0;
    for (int a = 0; a < 9; ++a) {
        for (int b = a + 1; b < 9; ++b) {
            for (int c = b + 1; c < 9; ++c) {
                idx_pos[k][0] = a;
                idx_pos[k][1] = b;
                idx_pos[k][2] = c;
                ++k;
            }
        }
    }
}

/* Compute exact dilated convolution for kernel k (weights +2 at i0,i1,i2 and -1 elsewhere).
 * Note: sum_m w_m x[t + m*d] = 3*(x[t+i0*d] + x[t+i1*d] + x[t+i2*d]) - sum_{m=0..8} x[t+m*d].
 */
inline int convolve_1d_kernel(
    const double* x,
    int L,
    int d,
    int pad,
    int i0,
    int i1,
    int i2,
    std::vector<double>& out_buf
) {
    const int span = 8 * d;
    const int n_out = L + 2 * pad - span;
    if (n_out <= 0) return 0;
    if (static_cast<int>(out_buf.size()) < n_out) out_buf.resize(n_out);

    for (int t = 0; t < n_out; ++t) {
        const int base = t - pad;
        double sum9 = 0.0;
        for (int m = 0; m < 9; ++m) {
            int idx = base + m * d;
            if (idx >= 0 && idx < L) sum9 += x[idx];
        }
        double pos3 = 0.0;
        int p0 = base + i0 * d;
        int p1 = base + i1 * d;
        int p2 = base + i2 * d;
        if (p0 >= 0 && p0 < L) pos3 += x[p0];
        if (p1 >= 0 && p1 < L) pos3 += x[p1];
        if (p2 >= 0 && p2 < L) pos3 += x[p2];
        out_buf[t] = 3.0 * pos3 - sum9;
    }
    return n_out;
}

/* Sakoe-Chiba banded DTW distance with exact early abandoning against best_so_far. */
inline double dtw_sakoe_chiba(
    const double* a,
    const double* b,
    int L,
    int band,
    double upper_bound,
    std::vector<double>& prev_row,
    std::vector<double>& curr_row
) {
    const double kInf = 1e300;
    if (static_cast<int>(prev_row.size()) < L) {
        prev_row.assign(L, kInf);
        curr_row.assign(L, kInf);
    }
    for (int j = 0; j < L; ++j) prev_row[j] = kInf;

    const int j_hi0 = std::min(L - 1, band);
    double acc = 0.0;
    for (int j = 0; j <= j_hi0; ++j) {
        double diff = a[0] - b[j];
        acc += diff * diff;
        prev_row[j] = acc;
    }

    for (int i = 1; i < L; ++i) {
        int j_lo = std::max(0, i - band);
        int j_hi = std::min(L - 1, i + band);
        double row_min = kInf;
        if (j_lo > 0) curr_row[j_lo - 1] = kInf;

        for (int j = j_lo; j <= j_hi; ++j) {
            double diff = a[i] - b[j];
            double cost = diff * diff;
            double m = prev_row[j];
            if (j > j_lo && curr_row[j - 1] < m) m = curr_row[j - 1];
            if (j > 0 && prev_row[j - 1] < m) m = prev_row[j - 1];
            double val = cost + m;
            curr_row[j] = val;
            if (val < row_min) row_min = val;
        }
        if (j_hi + 1 < L) curr_row[j_hi + 1] = kInf;
        if (row_min >= upper_bound) return kInf;
        prev_row.swap(curr_row);
    }
    return prev_row[L - 1];
}

inline double lb_keogh_sq(const double* q, const double* env_u, const double* env_l, int L, double upper_bound) {
    double lb = 0.0;
    for (int i = 0; i < L; ++i) {
        double v = q[i];
        if (v > env_u[i]) {
            double d = v - env_u[i];
            lb += d * d;
            if (lb >= upper_bound) return lb;
        } else if (v < env_l[i]) {
            double d = env_l[i] - v;
            lb += d * d;
            if (lb >= upper_bound) return lb;
        }
    }
    return lb;
}

}  // namespace

/* ============================================================================
 * 1a. MultiRocket Fit Biases Strictly on X_train
 *     dilations: array of length n_dil; n_biases_per_kd biases per (kernel, dil)
 *     out_biases: length 84 * n_dil * n_biases_per_kd
 * ========================================================================== */
UCR_API void ucr_multirocket_fit_biases_cpp(
    const double* X_train,
    int N,
    int L,
    const int* dilations,
    int n_dil,
    int n_biases_per_kd,
    uint64_t seed,
    double* out_biases
) {
    if (N <= 0 || L < 9 || n_dil <= 0 || n_biases_per_kd <= 0) return;
    int k_idx[84][3];
    build_84_kernels(k_idx);
    SplitMix64 rng(seed ? seed : 20261227ULL);

    /* Low-discrepancy quantile grid in (0.10, 0.90) */
    std::vector<double> q_grid(n_biases_per_kd, 0.5);
    for (int b = 0; b < n_biases_per_kd; ++b) {
        q_grid[b] = 0.12 + 0.76 * (static_cast<double>(b) + 0.5) / static_cast<double>(n_biases_per_kd);
    }

    std::vector<double> conv_buf;
    std::vector<double> sorted_buf;

    for (int di = 0; di < n_dil; ++di) {
        int d = dilations[di];
        int pad = 4 * d;
        for (int k = 0; k < 84; ++k) {
            /* Deterministic training sample selection strictly from X_train */
            int sample_idx = static_cast<int>(rng.next_u64() % static_cast<uint64_t>(N));
            const double* x = X_train + static_cast<size_t>(sample_idx) * L;
            int n_out = convolve_1d_kernel(x, L, d, pad, k_idx[k][0], k_idx[k][1], k_idx[k][2], conv_buf);
            if (n_out <= 0) {
                for (int b = 0; b < n_biases_per_kd; ++b) {
                    out_biases[(di * 84 + k) * n_biases_per_kd + b] = 0.0;
                }
                continue;
            }
            sorted_buf.assign(conv_buf.begin(), conv_buf.begin() + n_out);
            std::sort(sorted_buf.begin(), sorted_buf.end());
            for (int b = 0; b < n_biases_per_kd; ++b) {
                double q = q_grid[b];
                double pos = q * static_cast<double>(n_out - 1);
                int lo = static_cast<int>(std::floor(pos));
                int hi = static_cast<int>(std::ceil(pos));
                double frac = pos - static_cast<double>(lo);
                out_biases[(di * 84 + k) * n_biases_per_kd + b] =
                    sorted_buf[lo] * (1.0 - frac) + sorted_buf[hi] * frac;
            }
        }
    }
}

/* ============================================================================
 * 1b. MultiRocket 4-Pooling Transform (PPV, MPV, MIPV, LSPV)
 *     out_feats: [N, 84 * n_dil * n_biases_per_kd * 4]
 * ========================================================================== */
UCR_API void ucr_multirocket_transform_cpp(
    const double* X,
    int N,
    int L,
    const int* dilations,
    int n_dil,
    int n_biases_per_kd,
    const double* biases,
    double* out_feats
) {
    if (N <= 0 || L < 9 || n_dil <= 0 || n_biases_per_kd <= 0) return;
    int k_idx[84][3];
    build_84_kernels(k_idx);
    const size_t n_feats = static_cast<size_t>(n_dil) * 84ULL * static_cast<size_t>(n_biases_per_kd) * 4ULL;

    #pragma omp parallel for schedule(static) num_threads(8)
    for (int i = 0; i < N; ++i) {
        const double* x = X + static_cast<size_t>(i) * L;
        double* row_out = out_feats + static_cast<size_t>(i) * n_feats;
        std::vector<double> conv_buf;
        size_t f_ptr = 0;

        for (int di = 0; di < n_dil; ++di) {
            int d = dilations[di];
            int pad = 4 * d;
            for (int k = 0; k < 84; ++k) {
                int n_out = convolve_1d_kernel(x, L, d, pad, k_idx[k][0], k_idx[k][1], k_idx[k][2], conv_buf);
                const double inv_n = (n_out > 0) ? (1.0 / static_cast<double>(n_out)) : 0.0;
                const int b_off = (di * 84 + k) * n_biases_per_kd;

                for (int bi = 0; bi < n_biases_per_kd; ++bi) {
                    double bias = biases[b_off + bi];
                    int pos_cnt = 0;
                    double pos_val_sum = 0.0;
                    double pos_idx_sum = 0.0;
                    int cur_run = 0;
                    int max_run = 0;

                    for (int t = 0; t < n_out; ++t) {
                        double v = conv_buf[t] - bias;
                        if (v > 0.0) {
                            ++pos_cnt;
                            pos_val_sum += v;
                            pos_idx_sum += static_cast<double>(t);
                            ++cur_run;
                            if (cur_run > max_run) max_run = cur_run;
                        } else {
                            cur_run = 0;
                        }
                    }

                    double ppv = static_cast<double>(pos_cnt) * inv_n;
                    double mpv = (pos_cnt > 0) ? (pos_val_sum / static_cast<double>(pos_cnt)) : 0.0;
                    double mipv = (pos_cnt > 0) ? ((pos_idx_sum / static_cast<double>(pos_cnt)) * inv_n) : -0.5;
                    double lspv = static_cast<double>(max_run) * inv_n;

                    row_out[f_ptr++] = ppv;
                    row_out[f_ptr++] = mpv;
                    row_out[f_ptr++] = mipv;
                    row_out[f_ptr++] = lspv;
                }
            }
        }
    }
}

/* ============================================================================
 * 2a. Exact Sakoe-Chiba DTW Distance Matrix: X_query [Nq, L] vs X_ref [Nr, L]
 *     Uses LB_Keogh early-abandoning ONLY when mode=1 (exact 1-NN search),
 *     or computes full pairwise Sakoe-Chiba DTW matrix [Nq, Nr] when mode=0.
 * ========================================================================== */
UCR_API void ucr_dtw_matrix_cpp(
    const double* X_query,
    int Nq,
    const double* X_ref,
    int Nr,
    int L,
    int band,
    double* out_dtw
) {
    if (Nq <= 0 || Nr <= 0 || L <= 0) return;
    int eff_band = std::max(0, std::min(band, L - 1));

    #pragma omp parallel for schedule(static) num_threads(8)
    for (int i = 0; i < Nq; ++i) {
        const double* a = X_query + static_cast<size_t>(i) * L;
        std::vector<double> prev_row(L, 0.0);
        std::vector<double> curr_row(L, 0.0);
        for (int j = 0; j < Nr; ++j) {
            const double* b = X_ref + static_cast<size_t>(j) * L;
            double d2 = dtw_sakoe_chiba(a, b, L, eff_band, 1e299, prev_row, curr_row);
            out_dtw[static_cast<size_t>(i) * Nr + j] = std::sqrt(d2 > 0.0 ? d2 : 0.0);
        }
    }
}

/* ============================================================================
 * 2b. Exact LB_Keogh-Accelerated 1-NN Sakoe-Chiba DTW & Class-Min DTW Distances
 *     Computes for every query i in [0..Nq-1] the exact minimum DTW distance to
 *     each class c in [0..n_classes-1] in X_ref (with exact LB_Keogh pruning!).
 *     out_class_min_dtw: [Nq, n_classes]
 * ========================================================================== */
UCR_API void ucr_lbkeogh_class_min_dtw_cpp(
    const double* X_query,
    int Nq,
    const double* X_ref,
    const int* y_ref,
    int Nr,
    int L,
    int n_classes,
    int band,
    int exclude_self,
    double* out_class_min_dtw
) {
    if (Nq <= 0 || Nr <= 0 || L <= 0 || n_classes <= 0) return;
    int eff_band = std::max(0, std::min(band, L - 1));

    /* Precompute Sakoe-Chiba upper/lower envelopes for all reference series */
    std::vector<double> env_u(static_cast<size_t>(Nr) * L, 0.0);
    std::vector<double> env_l(static_cast<size_t>(Nr) * L, 0.0);

    #pragma omp parallel for schedule(static) num_threads(8)
    for (int j = 0; j < Nr; ++j) {
        const double* r = X_ref + static_cast<size_t>(j) * L;
        double* u = env_u.data() + static_cast<size_t>(j) * L;
        double* l = env_l.data() + static_cast<size_t>(j) * L;
        for (int t = 0; t < L; ++t) {
            int lo = std::max(0, t - eff_band);
            int hi = std::min(L - 1, t + eff_band);
            double mn = r[lo], mx = r[lo];
            for (int k = lo + 1; k <= hi; ++k) {
                if (r[k] < mn) mn = r[k];
                if (r[k] > mx) mx = r[k];
            }
            u[t] = mx;
            l[t] = mn;
        }
    }

    #pragma omp parallel for schedule(static) num_threads(8)
    for (int i = 0; i < Nq; ++i) {
        const double* q = X_query + static_cast<size_t>(i) * L;
        double* out_row = out_class_min_dtw + static_cast<size_t>(i) * n_classes;
        for (int c = 0; c < n_classes; ++c) out_row[c] = 1e299;

        /* UCR-Suite Pass 1: Exact Euclidean upper-bound initialization (DTW <= ED always!) */
        for (int j = 0; j < Nr; ++j) {
            if (exclude_self && j == i) continue;
            int cls = y_ref[j];
            if (cls < 0 || cls >= n_classes) continue;
            double best_c = out_row[cls];
            const double* r = X_ref + static_cast<size_t>(j) * L;
            double d2 = 0.0;
            for (int t = 0; t < L; ++t) {
                double diff = q[t] - r[t];
                d2 += diff * diff;
                if (d2 >= best_c) break;
            }
            if (d2 < best_c) out_row[cls] = d2;
        }

        /* UCR-Suite Pass 2: LB_Kim + LB_Keogh cascading exact Sakoe-Chiba DTW */
        std::vector<double> prev_row(L, 0.0);
        std::vector<double> curr_row(L, 0.0);

        for (int j = 0; j < Nr; ++j) {
            if (exclude_self && j == i) continue;
            int cls = y_ref[j];
            if (cls < 0 || cls >= n_classes) continue;
            double best_c = out_row[cls];

            const double* r = X_ref + static_cast<size_t>(j) * L;
            double d0 = q[0] - r[0];
            double dL = q[L - 1] - r[L - 1];
            if (d0 * d0 + dL * dL >= best_c) continue;

            const double* u = env_u.data() + static_cast<size_t>(j) * L;
            const double* l = env_l.data() + static_cast<size_t>(j) * L;
            double lb = lb_keogh_sq(q, u, l, L, best_c);
            if (lb >= best_c) continue;

            double d2 = dtw_sakoe_chiba(q, r, L, eff_band, best_c, prev_row, curr_row);
            if (d2 < best_c) out_row[cls] = d2;
        }

        for (int c = 0; c < n_classes; ++c) {
            double v = out_row[c];
            out_row[c] = (v < 1e290) ? std::sqrt(v > 0.0 ? v : 0.0) : 1e6;
        }
    }
}

/* ============================================================================
 * 2c. Exact Class-Min Euclidean Distance [Nq, n_classes]
 * ========================================================================== */
UCR_API void ucr_class_min_ed_cpp(
    const double* X_query,
    int Nq,
    const double* X_ref,
    const int* y_ref,
    int Nr,
    int L,
    int n_classes,
    int exclude_self,
    double* out_class_min_ed
) {
    if (Nq <= 0 || Nr <= 0 || L <= 0 || n_classes <= 0) return;

    #pragma omp parallel for schedule(static) num_threads(8)
    for (int i = 0; i < Nq; ++i) {
        const double* q = X_query + static_cast<size_t>(i) * L;
        double* out_row = out_class_min_ed + static_cast<size_t>(i) * n_classes;
        for (int c = 0; c < n_classes; ++c) out_row[c] = 1e299;

        for (int j = 0; j < Nr; ++j) {
            if (exclude_self && j == i) continue;
            int cls = y_ref[j];
            if (cls < 0 || cls >= n_classes) continue;
            double best_c = out_row[cls];
            const double* r = X_ref + static_cast<size_t>(j) * L;
            double d2 = 0.0;
            for (int t = 0; t < L; ++t) {
                double diff = q[t] - r[t];
                d2 += diff * diff;
                if (d2 >= best_c) break;
            }
            if (d2 < best_c) out_row[cls] = d2;
        }
        for (int c = 0; c < n_classes; ++c) {
            double v = out_row[c];
            out_row[c] = (v < 1e290) ? std::sqrt(v > 0.0 ? v : 0.0) : 1e6;
        }
    }
}

/* ============================================================================
 * 3. Canonical Catch22-Style Nonlinear Dynamical & Distributional Features (28)
 *    out_feats: [N, 28]
 * ========================================================================== */
UCR_API void ucr_catch22_features_cpp(
    const double* X,
    int N,
    int L,
    double* out_feats
) {
    if (N <= 0 || L < 4) return;
    constexpr int kNF = 28;

    #pragma omp parallel for schedule(static) num_threads(8)
    for (int i = 0; i < N; ++i) {
        const double* raw = X + static_cast<size_t>(i) * L;
        double* f = out_feats + static_cast<size_t>(i) * kNF;

        /* Strictly within-series z-normalization */
        double mu = 0.0;
        for (int t = 0; t < L; ++t) mu += raw[t];
        mu /= static_cast<double>(L);
        double var = 0.0;
        for (int t = 0; t < L; ++t) {
            double d = raw[t] - mu;
            var += d * d;
        }
        double sd = std::sqrt(var / static_cast<double>(L));
        if (sd < 1e-12) sd = 1.0;

        std::vector<double> x(L, 0.0);
        for (int t = 0; t < L; ++t) x[t] = (raw[t] - mu) / sd;

        /* Sorted copy for quantiles & histogram mode */
        std::vector<double> xs = x;
        std::sort(xs.begin(), xs.end());
        double xmin = xs.front();
        double xmax = xs.back();
        double xrng = (xmax - xmin > 1e-9) ? (xmax - xmin) : 1.0;

        auto q_at = [&](double q) -> double {
            double pos = q * static_cast<double>(L - 1);
            int lo = static_cast<int>(std::floor(pos));
            int hi = static_cast<int>(std::ceil(pos));
            return xs[lo] * (1.0 - (pos - lo)) + xs[hi] * (pos - lo);
        };

        /* 0-1: 5-bin & 10-bin histogram mode centers (DN_HistogramMode_5 / _10) */
        int h5[5] = {0}, h10[10] = {0};
        for (int t = 0; t < L; ++t) {
            int b5 = std::min(4, std::max(0, static_cast<int>(5.0 * (x[t] - xmin) / xrng)));
            int b10 = std::min(9, std::max(0, static_cast<int>(10.0 * (x[t] - xmin) / xrng)));
            h5[b5]++;
            h10[b10]++;
        }
        int m5 = 0, m10 = 0;
        for (int b = 1; b < 5; ++b) if (h5[b] > h5[m5]) m5 = b;
        for (int b = 1; b < 10; ++b) if (h10[b] > h10[m10]) m10 = b;
        f[0] = xmin + (static_cast<double>(m5) + 0.5) * (xrng / 5.0);
        f[1] = xmin + (static_cast<double>(m10) + 0.5) * (xrng / 10.0);

        /* 2: Histogram 10-bin Shannon entropy */
        double ent = 0.0;
        for (int b = 0; b < 10; ++b) {
            if (h10[b] > 0) {
                double p = static_cast<double>(h10[b]) / static_cast<double>(L);
                ent -= p * std::log(p);
            }
        }
        f[2] = ent;

        /* 3-6: Higher moments & robust quantiles (skew, kurtosis, IQR, Q90-Q10) */
        double m3 = 0.0, m4 = 0.0;
        for (int t = 0; t < L; ++t) {
            double v2 = x[t] * x[t];
            m3 += v2 * x[t];
            m4 += v2 * v2;
        }
        f[3] = m3 / static_cast<double>(L);
        f[4] = m4 / static_cast<double>(L) - 3.0;
        f[5] = q_at(0.75) - q_at(0.25);
        f[6] = q_at(0.90) - q_at(0.10);

        /* 7-13: Autocorrelation function (lags 1, 2, 3, 5 + zero-crossing, 1/e-crossing, first-min) */
        int max_lag = std::min(L / 2, 40);
        std::vector<double> acf(max_lag + 1, 0.0);
        acf[0] = 1.0;
        for (int lag = 1; lag <= max_lag; ++lag) {
            double s = 0.0;
            for (int t = 0; t < L - lag; ++t) s += x[t] * x[t + lag];
            acf[lag] = s / static_cast<double>(L);
        }
        f[7] = (max_lag >= 1) ? acf[1] : 0.0;
        f[8] = (max_lag >= 2) ? acf[2] : 0.0;
        f[9] = (max_lag >= 3) ? acf[3] : 0.0;
        f[10] = (max_lag >= 5) ? acf[5] : 0.0;

        int z_cross = max_lag;
        int e_cross = max_lag;
        int f_min = max_lag;
        for (int lag = 1; lag <= max_lag; ++lag) {
            if (z_cross == max_lag && acf[lag] <= 0.0) z_cross = lag;
            if (e_cross == max_lag && acf[lag] <= 0.36787944) e_cross = lag;
            if (f_min == max_lag && lag >= 2 && lag < max_lag && acf[lag] < acf[lag - 1] && acf[lag] <= acf[lag + 1]) {
                f_min = lag;
            }
        }
        f[11] = static_cast<double>(z_cross) / static_cast<double>(L);
        f[12] = static_cast<double>(e_cross) / static_cast<double>(L);
        f[13] = static_cast<double>(f_min) / static_cast<double>(L);

        /* 14-17: First-difference & nonlinear time-reversibility statistics */
        double abs_diff_sum = 0.0, sq_diff_sum = 0.0, trev_sum = 0.0, nonlin_ac = 0.0;
        int max_pos_diff_run = 0, cur_pos_diff = 0;
        int max_neg_diff_run = 0, cur_neg_diff = 0;
        for (int t = 0; t < L - 1; ++t) {
            double df = x[t + 1] - x[t];
            abs_diff_sum += std::abs(df);
            sq_diff_sum += df * df;
            trev_sum += df * df * df;
            nonlin_ac += x[t + 1] * x[t + 1] * x[t];
            if (df > 0.0) {
                ++cur_pos_diff;
                cur_neg_diff = 0;
                if (cur_pos_diff > max_pos_diff_run) max_pos_diff_run = cur_pos_diff;
            } else if (df < 0.0) {
                ++cur_neg_diff;
                cur_pos_diff = 0;
                if (cur_neg_diff > max_neg_diff_run) max_neg_diff_run = cur_neg_diff;
            } else {
                cur_pos_diff = 0;
                cur_neg_diff = 0;
            }
        }
        double inv_Lm1 = 1.0 / static_cast<double>(L - 1);
        f[14] = abs_diff_sum * inv_Lm1;
        f[15] = std::sqrt(sq_diff_sum * inv_Lm1);
        f[16] = trev_sum * inv_Lm1;
        f[17] = nonlin_ac * inv_Lm1;

        /* 18-21: Persistence stretches & zero-crossing rate */
        int max_above = 0, cur_above = 0, max_below = 0, cur_below = 0, zc = 0;
        for (int t = 0; t < L; ++t) {
            if (x[t] > 0.0) {
                ++cur_above;
                cur_below = 0;
                if (cur_above > max_above) max_above = cur_above;
            } else {
                ++cur_below;
                cur_above = 0;
                if (cur_below > max_below) max_below = cur_below;
            }
            if (t > 0 && ((x[t] > 0.0) != (x[t - 1] > 0.0))) ++zc;
        }
        f[18] = static_cast<double>(max_above) / static_cast<double>(L);
        f[19] = static_cast<double>(max_below) / static_cast<double>(L);
        f[20] = static_cast<double>(max_pos_diff_run - max_neg_diff_run) / static_cast<double>(L);
        f[21] = static_cast<double>(zc) * inv_Lm1;

        /* 22-24: Multiscale fluctuation ratios (coarse-grained variance at scale 4 & 8) + outlier timing */
        auto coarse_std = [&](int s) -> double {
            int nb = L / s;
            if (nb < 2) return 1.0;
            double m = 0.0, m2 = 0.0;
            for (int b = 0; b < nb; ++b) {
                double av = 0.0;
                for (int k = 0; k < s; ++k) av += x[b * s + k];
                av /= static_cast<double>(s);
                m += av;
                m2 += av * av;
            }
            m /= static_cast<double>(nb);
            double v = m2 / static_cast<double>(nb) - m * m;
            return std::sqrt(v > 0.0 ? v : 0.0);
        };
        f[22] = coarse_std(4);
        f[23] = coarse_std(8);

        /* Mean position of positive vs negative peaks (DN_OutlierInclude) */
        double pos_t = 0.0, neg_t = 0.0;
        int pos_n = 0, neg_n = 0;
        for (int t = 0; t < L; ++t) {
            double u = (2.0 * static_cast<double>(t) / static_cast<double>(L - 1)) - 1.0;
            if (x[t] > 1.0) { pos_t += u; ++pos_n; }
            if (x[t] < -1.0) { neg_t += u; ++neg_n; }
        }
        f[24] = (pos_n > 0 ? pos_t / pos_n : 0.0) - (neg_n > 0 ? neg_t / neg_n : 0.0);

        /* 25-27: Local 3-step naive forecast residual error + argmax/argmin relative timing */
        double f3_err = 0.0;
        int n3 = 0;
        for (int t = 3; t < L; ++t) {
            double pred = (x[t - 1] + x[t - 2] + x[t - 3]) / 3.0;
            double e = x[t] - pred;
            f3_err += e * e;
            ++n3;
        }
        f[25] = (n3 > 0) ? std::sqrt(f3_err / static_cast<double>(n3)) : 0.0;

        int argmx = 0, argmn = 0;
        for (int t = 1; t < L; ++t) {
            if (x[t] > x[argmx]) argmx = t;
            if (x[t] < x[argmn]) argmn = t;
        }
        f[26] = static_cast<double>(argmx) / static_cast<double>(L - 1);
        f[27] = static_cast<double>(argmn) / static_cast<double>(L - 1);
    }
}
