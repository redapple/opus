#ifndef BANDS_AVX2_H
#define BANDS_AVX2_H

#include "arch.h"

#include "avx2_guards.h"
#if defined(OPUS_CELT_AVX2_NO_QEXT)
#define BANDS_HAVE_AVX2 1
/* Rough CDF of x[j]^2*N used by spreading_decision(): tcount[k] counts the
   samples with x^2*N below 0.25, 0.0625 and 0.015625. Bit-identical to the
   scalar loop. */
void spread_count_avx2(const celt_norm *x, int N, int *tcount);

/* Bit-identical to the scalar haar1() in bands.c (same multiplications and
   additions, no FMA). */
void haar1_avx2(celt_norm *X, int N0, int stride);

/* f[j] = x[j]*g for j<n: the same single IEEE multiply as the scalar loop in
   denormalise_bands() (float build), so bit-identical. */
void denorm_scale_avx2(float *f, const float *x, int n, float g);
#endif

#endif
