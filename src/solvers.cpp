#include "tensorforge/solvers.hpp"
#include "tensorforge/linalg.hpp"
#include "tensorforge/ops.hpp"
#include "tensorforge/reduce.hpp"
#include <stdexcept>
#include <algorithm>
#include <cmath>
#include <vector>

namespace tf {

static Tensor ensure_vec(const Tensor& v, const char* name) {
    if (v.ndim() == 1) return v;
    if (v.ndim() == 2 && v.dim(1) == 1) return v.reshape({v.dim(0)});
    if (v.ndim() == 2 && v.dim(0) == 1) return v.reshape({v.dim(1)});
    throw std::invalid_argument(std::string(name) + " must be vector or [N,1]");
}

Tensor cg(const Tensor& A, const Tensor& b,
          Tensor x0, float tol, size_t maxiter,
          std::vector<float>* residuals) {
    if (A.ndim() != 2 || A.dim(0) != A.dim(1)) {
        throw std::invalid_argument("cg: A must be square");
    }
    size_t N = A.dim(0);
    Tensor bb = ensure_vec(b, "b");
    if (bb.numel() != N) throw std::invalid_argument("cg: b size mismatch with A");

    if (maxiter == 0) maxiter = std::min<size_t>(2 * N, 2000);

    Tensor x = (x0.numel() == N) ? ensure_vec(x0, "x0") : Tensor::zeros({N});
    Tensor r = ::tf::sub(bb, matmul(A, x.reshape({N,1})).reshape({N}));
    // explicit copy for p (no reliable clone in base Tensor for this build)
    Tensor p = Tensor(r.shape());
    {
        const float* rp = r.data_ptr();
        float* pp = p.data_ptr();
        for (size_t i=0; i<N; ++i) pp[i] = rp[i];
    }

    float bnorm = std::sqrt( dot(bb, bb) ) + 1e-12f;
    float rnorm = std::sqrt( dot(r, r) );

    if (residuals) residuals->clear();
    if (residuals) residuals->push_back(rnorm);

    if (rnorm / bnorm < tol) return x;

    for (size_t k = 0; k < maxiter; ++k) {
        Tensor Ap = matmul(A, p.reshape({N,1})).reshape({N});
        float pAp = dot(p, Ap);
        if (std::abs(pAp) < 1e-20f) break; // breakdown

        float alpha = dot(r, r) / pAp;
        // x = x + alpha * p
        float* xp = x.data_ptr();
        const float* pp = p.data_ptr();
        for (size_t i=0; i<N; ++i) xp[i] += alpha * pp[i];

        // r = r - alpha * Ap
        float* rp = r.data_ptr();
        const float* app = Ap.data_ptr();
        for (size_t i=0; i<N; ++i) rp[i] -= alpha * app[i];

        float rnorm_new = std::sqrt( dot(r, r) );
        if (residuals) residuals->push_back(rnorm_new);

        if (rnorm_new / bnorm < tol) break;

        float beta = (rnorm_new * rnorm_new) / (rnorm * rnorm + 1e-20f);
        // p = r + beta * p   (mutate p in place)
        float* pp_mut = p.data_ptr();
        for (size_t i=0; i<N; ++i) pp_mut[i] = rp[i] + beta * pp_mut[i];

        rnorm = rnorm_new;
    }
    return x;
}

Tensor pcg_diag(const Tensor& A, const Tensor& b, Tensor x0, float tol, size_t maxiter) {
    // Very light Jacobi-style: use diag(A) as preconditioner approx
    if (A.ndim() != 2 || A.dim(0) != A.dim(1)) throw std::invalid_argument("pcg_diag: A square");
    size_t N = A.dim(0);
    Tensor bb = ensure_vec(b, "b");

    // extract diagonal
    Tensor Minv = Tensor::zeros({N});
    const float* Ap = A.data_ptr();
    float* Mp = Minv.data_ptr();
    for (size_t i=0; i<N; ++i) {
        float d = Ap[i*N + i];
        Mp[i] = (std::abs(d) > 1e-12f) ? (1.0f / d) : 1.0f;
    }

    // Apply one step of preconditioning idea by scaling residual in CG-like loop
    // For simplicity and quality, run a few CG steps with preconditioned residual
    Tensor x = (x0.numel() == N) ? ensure_vec(x0,"x0") : Tensor::zeros({N});
    Tensor r = ::tf::sub(bb, matmul(A, x.reshape({N,1})).reshape({N}));

    // z = M^{-1} r (elementwise)
    Tensor z = Tensor::zeros({N});
    float* zp = z.data_ptr();
    const float* rp = r.data_ptr();
    for (size_t i=0; i<N; ++i) zp[i] = Mp[i] * rp[i];

    Tensor p = z; // copy
    float bnorm = std::sqrt(dot(bb, bb)) + 1e-12f;
    if (maxiter == 0) maxiter = std::min<size_t>(2*N, 2000);

    for (size_t k=0; k<maxiter; ++k) {
        Tensor Ap = matmul(A, p.reshape({N,1})).reshape({N});
        float rz = dot(r, z);
        float pAp = dot(p, Ap);
        if (std::abs(pAp) < 1e-20f) break;

        float alpha = rz / pAp;
        float* xp = x.data_ptr();
        const float* pp = p.data_ptr();
        for (size_t i=0; i<N; ++i) xp[i] += alpha * pp[i];

        // update r
        float* rpp = r.data_ptr();
        const float* app = Ap.data_ptr();
        for (size_t i=0; i<N; ++i) rpp[i] -= alpha * app[i];

        float rnorm = std::sqrt(dot(r, r));
        if (rnorm / bnorm < tol) break;

        // new z
        for (size_t i=0; i<N; ++i) zp[i] = Mp[i] * rpp[i];

        float rz_new = dot(r, z);
        float beta = rz_new / (rz + 1e-20f);
        float* pp_mut = p.data_ptr();
        for (size_t i=0; i<N; ++i) pp_mut[i] = zp[i] + beta * pp_mut[i];

        rz = rz_new;
    }
    return x;
}

float residual_norm(const Tensor& A, const Tensor& x, const Tensor& b) {
    Tensor Ax = matmul(A, x.reshape({x.numel(), 1})).reshape({b.numel()});
    Tensor r = ::tf::sub(ensure_vec(b, "b"), Ax);
    return std::sqrt( dot(r, r) );
}

} // namespace tf
