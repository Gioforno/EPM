#include <cmath>
#include <cstdio>
#include <algorithm>

// returns the normalized error; A = no cutoff (reference), D = with cutoff
double cutoffQuality(const float* A, const float* D, int W, int H, double tol = 0.01)
{
    const int N = W * H;
    double sAbsErr = 0, sAbsRef = 0, sSqErr = 0, sSqRef = 0, maxErr = 0, maxRef = 0;

    for (int i = 0; i < N; ++i) {
        double a = A[i], d = D[i];
        double e = std::fabs(a - d);
        sAbsErr += e;          sAbsRef += std::fabs(a);
        sSqErr  += e * e;      sSqRef  += a * a;
        maxErr = std::max(maxErr, e);
        maxRef = std::max(maxRef, std::fabs(a));
    }

    double normErr = sAbsErr / sAbsRef;
    printf("normalized error : %.4f %%\n", 100.0 * normErr);
    printf("RMS error        : %.4f %%\n", 100.0 * std::sqrt(sSqErr / sSqRef));
    printf("max error        : %.4f %% of max|A|\n", 100.0 * maxErr / maxRef);
    printf("verdict (tol %.1f%%): %s\n", 100.0 * tol, normErr <= tol ? "GOOD" : "NOT good enough");
    return normErr;
}

