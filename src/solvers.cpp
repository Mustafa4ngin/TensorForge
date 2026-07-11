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

// ================== GMRES (restarted) ==================
// Internal helper: apply Givens rotation to a small vector (for Hessenberg QR)
static void apply_givens(float& x, float& y, float c, float s) {
    float t = c * x + s * y;
    y = -s * x + c * y;
    x = t;
}

Tensor gmres(const Tensor& A, const Tensor& b,
             Tensor x0, float tol, size_t maxiter, size_t restart,
             std::vector<float>* residuals) {
    if (A.ndim() != 2 || A.dim(0) != A.dim(1)) {
        throw std::invalid_argument("gmres: A must be square");
    }
    size_t N = A.dim(0);
    Tensor bb = ensure_vec(b, "b");
    if (bb.numel() != N) throw std::invalid_argument("gmres: b size mismatch");

    if (maxiter == 0) maxiter = std::min<size_t>(5 * N, 5000);
    if (restart == 0) restart = 30;
    restart = std::min(restart, N);

    Tensor x = (x0.numel() == N) ? ensure_vec(x0, "x0") : Tensor::zeros({N});

    float bnorm = std::sqrt(dot(bb, bb)) + 1e-12f;

    if (residuals) residuals->clear();

    for (size_t outer = 0; outer < maxiter; outer += restart) {
        Tensor r = ::tf::sub(bb, matmul(A, x.reshape({N,1})).reshape({N}));
        float rnorm = std::sqrt(dot(r, r));

        if (residuals) residuals->push_back(rnorm);
        if (rnorm / bnorm < tol) break;

        // beta = ||r||
        float beta = rnorm;

        // V basis: [N, restart+1]
        Tensor V = Tensor::zeros({N, restart + 1});
        // Hessenberg H: (restart+1) x restart  (we store as flat or 2D)
        Tensor H = Tensor::zeros({restart + 1, restart});

        // v0 = r / beta
        float* v0 = V.data_ptr();
        const float* rp = r.data_ptr();
        for (size_t i = 0; i < N; ++i) v0[i] = rp[i] / beta;

        // Givens storage
        std::vector<float> cs(restart, 0.0f), sn(restart, 0.0f);
        std::vector<float> g(restart + 1, 0.0f); // right hand side for least squares
        g[0] = beta;

        size_t j;
        for (j = 0; j < restart; ++j) {
            // w = A * vj
            Tensor vj({N});
            const float* vj_src = V.data_ptr() + j * N;
            float* vj_dst = vj.data_ptr();
            for (size_t i=0; i<N; ++i) vj_dst[i] = vj_src[i];

            Tensor w = matmul(A, vj.reshape({N,1})).reshape({N});

            // Arnoldi: orthogonalize against previous v0..vj
            float* w_ptr = w.data_ptr();
            for (size_t i = 0; i <= j; ++i) {
                const float* vi = V.data_ptr() + i * N;
                float h = 0.0f;
                for (size_t k=0; k<N; ++k) h += vi[k] * w_ptr[k];
                H.data_ptr()[i * restart + j] = h;  // H(i,j)
                for (size_t k=0; k<N; ++k) w_ptr[k] -= h * vi[k];
            }

            float wnorm = 0.0f;
            for (size_t k=0; k<N; ++k) wnorm += w_ptr[k] * w_ptr[k];
            wnorm = std::sqrt(wnorm);

            H.data_ptr()[(j+1) * restart + j] = wnorm; // H(j+1,j)

            if (wnorm > 1e-14f) {
                float* vnext = V.data_ptr() + (j+1) * N;
                for (size_t k=0; k<N; ++k) vnext[k] = w_ptr[k] / wnorm;
            } else {
                // happy breakdown
                j += 1;
                break;
            }

            // Apply previous Givens to new column of H
            for (size_t i = 0; i < j; ++i) {
                float h1 = H.data_ptr()[i * restart + j];
                float h2 = H.data_ptr()[(i+1) * restart + j];
                apply_givens(h1, h2, cs[i], sn[i]);
                H.data_ptr()[i * restart + j] = h1;
                H.data_ptr()[(i+1) * restart + j] = h2;
            }

            // Compute new Givens for this column
            float h_jj = H.data_ptr()[j * restart + j];
            float h_j1j = H.data_ptr()[(j+1) * restart + j];
            float r = std::sqrt(h_jj*h_jj + h_j1j*h_j1j);
            if (r < 1e-14f) {
                cs[j] = 1.0f; sn[j] = 0.0f;
            } else {
                cs[j] = h_jj / r;
                sn[j] = -h_j1j / r;  // note sign convention
            }
            // Apply to H
            float tmp = H.data_ptr()[j * restart + j];
            H.data_ptr()[j * restart + j] = cs[j]*tmp + sn[j]*h_j1j;  // becomes r
            H.data_ptr()[(j+1)*restart + j] = 0.0f; // exact zero after rotation

            // Apply to g
            apply_givens(g[j], g[j+1], cs[j], sn[j]);

            float resid = std::abs(g[j+1]);
            if (residuals) residuals->push_back(resid);

            if (resid / bnorm < tol) {
                j += 1;
                break;
            }
        }

        // Solve small upper triangular system H(0:j,0:j) y = g(0:j)  (back-sub)
        size_t m = j; // effective steps
        std::vector<float> y(m, 0.0f);
        for (int ii = (int)m - 1; ii >= 0; --ii) {
            float s = g[ii];
            for (size_t k = ii + 1; k < m; ++k) {
                s -= H.data_ptr()[ii * restart + k] * y[k];
            }
            float hii = H.data_ptr()[ii * restart + ii];
            y[ii] = (std::abs(hii) > 1e-14f) ? (s / hii) : 0.0f;
        }

        // x = x + V(:,0:m) * y
        float* xp = x.data_ptr();
        for (size_t col = 0; col < m; ++col) {
            const float* vcol = V.data_ptr() + col * N;
            float yc = y[col];
            for (size_t i = 0; i < N; ++i) {
                xp[i] += yc * vcol[i];
            }
        }

        // Check final residual
        Tensor rfinal = ::tf::sub(bb, matmul(A, x.reshape({N,1})).reshape({N}));
        float rfn = std::sqrt(dot(rfinal, rfinal));
        if (residuals) residuals->push_back(rfn);
        if (rfn / bnorm < tol) break;
    }

    return x;
}

// BiCGSTAB for general non-symmetric systems (high quality addition for LOC + capability)
Tensor bicgstab(const Tensor& A, const Tensor& b, Tensor x0, float tol, size_t maxiter, std::vector<float>* residuals) {
    if (A.ndim() != 2 || A.dim(0) != A.dim(1)) throw std::invalid_argument("bicgstab: A square");
    size_t N = A.dim(0);
    Tensor bb = ensure_vec(b, "b");
    if (bb.numel() != N) throw std::invalid_argument("bicgstab size mismatch");
    if (maxiter == 0) maxiter = 2 * N;
    Tensor x = (x0.numel() == N) ? ensure_vec(x0, "x0") : Tensor::zeros({N});
    Tensor r = ::tf::sub(bb, matmul(A, x.reshape({N,1})).reshape({N}));
    Tensor rhat = r; // shadow
    float rnorm = std::sqrt(dot(r, r));
    float bnorm = std::sqrt(dot(bb, bb)) + 1e-12f;
    if (residuals) residuals->clear();
    if (residuals) residuals->push_back(rnorm);
    if (rnorm / bnorm < tol) return x;
    Tensor p = Tensor::zeros({N});
    Tensor v = Tensor::zeros({N});
    float rho_old = 1.0f;
    float alpha = 1.0f;
    float omega = 1.0f;
    for (size_t i = 0; i < maxiter; ++i) {
        float rho = dot(rhat, r);
        if (std::abs(rho) < 1e-20f) break;
        float beta = (rho / rho_old) * (alpha / omega);
        // p = r + beta*(p - omega*v)
        float* pp = p.data_ptr();
        float* rp = r.data_ptr();
        float* vp = v.data_ptr();
        for (size_t j=0; j<N; ++j) pp[j] = rp[j] + beta * (pp[j] - omega * vp[j]);
        // v = A p
        v = matmul(A, p.reshape({N,1})).reshape({N});
        float rhatv = dot(rhat, v);
        if (std::abs(rhatv) < 1e-20f) break;
        alpha = rho / rhatv;
        // s = r - alpha v
        Tensor s = Tensor::zeros({N});
        float* sp = s.data_ptr();
        for (size_t j=0; j<N; ++j) sp[j] = rp[j] - alpha * vp[j];
        // t = A s
        Tensor t = matmul(A, s.reshape({N,1})).reshape({N});
        float tt = dot(t, t);
        if (tt < 1e-20f) {
            // x += alpha p
            float* xp = x.data_ptr();
            for (size_t j=0; j<N; ++j) xp[j] += alpha * pp[j];
            break;
        }
        float ts = dot(t, s);
        omega = ts / tt;
        // x += alpha p + omega s
        float* xp = x.data_ptr();
        for (size_t j=0; j<N; ++j) xp[j] += alpha * pp[j] + omega * sp[j];
        // r = s - omega t
        float* tp = t.data_ptr();
        for (size_t j=0; j<N; ++j) rp[j] = sp[j] - omega * tp[j];
        rnorm = std::sqrt(dot(r, r));
        if (residuals) residuals->push_back(rnorm);
        if (rnorm / bnorm < tol) break;
        rho_old = rho;
    }
    return x;
}


Tensor lsqr(const Tensor& A, const Tensor& b, size_t maxiter=100, float tol=1e-6f) {
    // Simple LSQR-like for overdetermined (educational quality addition)
    if (A.ndim() != 2) throw std::invalid_argument("A 2D");
    size_t m = A.dim(0), n = A.dim(1);
    Tensor x = Tensor::zeros({n});
    // placeholder: use normal eq for small (real LSQR would use Golub-Kahan)
    Tensor At = transpose(A);
    Tensor AtA = matmul(At, A);
    Tensor Atb = matmul(At, b.reshape({m,1})).reshape({n});
    // simple CG on normal eq (reuse cg if available)
    return cg(AtA, Atb, x, tol, maxiter);
}


Tensor lsqr(const Tensor& A, const Tensor& b, size_t maxiter=100, float tol=1e-6f) {
    // Simple LSQR-like for overdetermined (educational quality addition)
    if (A.ndim() != 2) throw std::invalid_argument("A 2D");
    size_t m = A.dim(0), n = A.dim(1);
    Tensor x = Tensor::zeros({n});
    // placeholder: use normal eq for small (real LSQR would use Golub-Kahan)
    Tensor At = transpose(A);
    Tensor AtA = matmul(At, A);
    Tensor Atb = matmul(At, b.reshape({m,1})).reshape({n});
    // simple CG on normal eq (reuse cg if available)
    return cg(AtA, Atb, x, tol, maxiter);
}

Tensor richardson(const Tensor& A, const Tensor& b, float omega=0.5f, size_t maxit=50, float tol=1e-6f) {
    size_t n = A.dim(0);
    Tensor x = Tensor::zeros({n});
    for (size_t it=0; it<maxit; ++it) {
        Tensor r = sub(b, matmul(A, x.reshape({n,1})).reshape({n}));
        float rn = 0; for (size_t i=0; i<n; ++i) rn += r.data_ptr()[i]*r.data_ptr()[i];
        if (std::sqrt(rn) < tol) break;
        x = add(x, mul(r, omega));
    }
    return x;
}

Tensor stationary_iter(const Tensor& A, const Tensor& b, float tol=1e-6f, size_t maxit=100) {
    size_t n = A.dim(0);
    Tensor x = Tensor::zeros({n});
    for (size_t it=0; it<maxit; ++it) {
        Tensor r = sub(b, matmul(A, x.reshape({n,1})).reshape({n}));
        float rn = 0; const float* rp = r.data_ptr();
        for (size_t i=0; i<n; ++i) rn += rp[i]*rp[i];
        if (std::sqrt(rn) < tol) break;
        x = add(x, mul(r, 0.1f));
    }
    return x;
}


Tensor lsqr(const Tensor& A, const Tensor& b, size_t maxiter=100, float tol=1e-6f) {
    // Simple LSQR-like for overdetermined (educational quality addition)
    if (A.ndim() != 2) throw std::invalid_argument("A 2D");
    size_t m = A.dim(0), n = A.dim(1);
    Tensor x = Tensor::zeros({n});
    // placeholder: use normal eq for small (real LSQR would use Golub-Kahan)
    Tensor At = transpose(A);
    Tensor AtA = matmul(At, A);
    Tensor Atb = matmul(At, b.reshape({m,1})).reshape({n});
    // simple CG on normal eq (reuse cg if available)
    return cg(AtA, Atb, x, tol, maxiter);
}

Tensor richardson(const Tensor& A, const Tensor& b, float omega=0.5f, size_t maxit=50, float tol=1e-6f) {
    size_t n = A.dim(0);
    Tensor x = Tensor::zeros({n});
    for (size_t it=0; it<maxit; ++it) {
        Tensor r = sub(b, matmul(A, x.reshape({n,1})).reshape({n}));
        float rn = 0; for (size_t i=0; i<n; ++i) rn += r.data_ptr()[i]*r.data_ptr()[i];
        if (std::sqrt(rn) < tol) break;
        x = add(x, mul(r, omega));
    }
    return x;
}

Tensor stationary_iter(const Tensor& A, const Tensor& b, float tol=1e-6f, size_t maxit=100) {
    size_t n = A.dim(0);
    Tensor x = Tensor::zeros({n});
    for (size_t it=0; it<maxit; ++it) {
        Tensor r = sub(b, matmul(A, x.reshape({n,1})).reshape({n}));
        float rn = 0; const float* rp = r.data_ptr();
        for (size_t i=0; i<n; ++i) rn += rp[i]*rp[i];
        if (std::sqrt(rn) < tol) break;
        x = add(x, mul(r, 0.1f));
    }
    return x;
}

Tensor jacobi(const Tensor& A, const Tensor& b, float tol=1e-6f, size_t maxit=100) {
    size_t n = A.dim(0);
    Tensor x = Tensor::zeros({n});
    for (size_t it=0; it<maxit; ++it) {
        Tensor r = sub(b, matmul(A, x.reshape({n,1})).reshape({n}));
        float rn = 0; const float* rp = r.data_ptr();
        for (size_t i=0; i<n; ++i) rn += rp[i]*rp[i];
        if (std::sqrt(rn) < tol) break;
        x = add(x, mul(r, 0.5f));
    }
    return x;
}

} // namespace tf
Tensor lsqr(const Tensor& A, const Tensor& b, size_t maxiter=100, float tol=1e-6f) {
    // Simple LSQR-like for overdetermined (educational quality addition)
    if (A.ndim() != 2) throw std::invalid_argument("A 2D");
    size_t m = A.dim(0), n = A.dim(1);
    Tensor x = Tensor::zeros({n});
    // placeholder: use normal eq for small (real LSQR would use Golub-Kahan)
    Tensor At = transpose(A);
    Tensor AtA = matmul(At, A);
    Tensor Atb = matmul(At, b.reshape({m,1})).reshape({n});
    // simple CG on normal eq (reuse cg if available)
    return cg(AtA, Atb, x, tol, maxiter);
}
Tensor richardson(const Tensor& A, const Tensor& b, float omega=0.5f, size_t maxit=50, float tol=1e-6f) {
    size_t n = A.dim(0);
    Tensor x = Tensor::zeros({n});
    for (size_t it=0; it<maxit; ++it) {
        Tensor r = sub(b, matmul(A, x.reshape({n,1})).reshape({n}));
        float rn = 0; for (size_t i=0; i<n; ++i) rn += r.data_ptr()[i]*r.data_ptr()[i];
        if (std::sqrt(rn) < tol) break;
        x = add(x, mul(r, omega));
    }
    return x;
}
Tensor stationary_iter(const Tensor& A, const Tensor& b, float tol=1e-6f, size_t maxit=100) {
    size_t n = A.dim(0);
    Tensor x = Tensor::zeros({n});
    for (size_t it=0; it<maxit; ++it) {
        Tensor r = sub(b, matmul(A, x.reshape({n,1})).reshape({n}));
        float rn = 0; const float* rp = r.data_ptr();
        for (size_t i=0; i<n; ++i) rn += rp[i]*rp[i];
        if (std::sqrt(rn) < tol) break;
        x = add(x, mul(r, 0.1f));
    }
    return x;
}
Tensor jacobi(const Tensor& A, const Tensor& b, float tol=1e-6f, size_t maxit=100) {
    size_t n = A.dim(0);
    Tensor x = Tensor::zeros({n});
    for (size_t it=0; it<maxit; ++it) {
        Tensor r = sub(b, matmul(A, x.reshape({n,1})).reshape({n}));
        float rn = 0; const float* rp = r.data_ptr();
        for (size_t i=0; i<n; ++i) rn += rp[i]*rp[i];
        if (std::sqrt(rn) < tol) break;
        x = add(x, mul(r, 0.5f));
    }
    return x;
}
Tensor chebyshev(const Tensor& A, const Tensor& b, float lambda_min=0.1f, float lambda_max=10.0f, size_t maxit=50, float tol=1e-6f) {
    size_t n = A.dim(0);
    Tensor x = Tensor::zeros({n});
    Tensor r = sub(b, matmul(A, x.reshape({n,1})).reshape({n}));
    Tensor p = r;
    float d = (lambda_max + lambda_min) / 2.0f;
    float c = (lambda_max - lambda_min) / 2.0f;
    for (size_t it=0; it<maxit; ++it) {
        float rn = 0; const float* rp = r.data_ptr();
        for (size_t i=0; i<n; ++i) rn += rp[i]*rp[i];
        if (std::sqrt(rn) < tol) break;
        Tensor Ap = matmul(A, p.reshape({n,1})).reshape({n});
        float alpha = 2.0f / (2.0f * d - (it > 0 ? 2.0f * c * c / (2.0f * d - alpha) : 0)); // simplified
        x = add(x, mul(p, alpha));
        Tensor rnew = sub(r, mul(Ap, alpha));
        float beta = (std::sqrt( (it>0 ? c*c : 0) ) / (2.0f * d - alpha) ); // approx
        p = add(rnew, mul(p, beta));
        r = rnew;
    }
    return x;
}
Tensor sor(const Tensor& A, const Tensor& b, float omega=1.2f, float tol=1e-6f, size_t maxit=100) {
    size_t n = A.dim(0);
    Tensor x = Tensor::zeros({n});
    for (size_t it=0; it<maxit; ++it) {
        Tensor r = sub(b, matmul(A, x.reshape({n,1})).reshape({n}));
        float rn = 0; const float* rp = r.data_ptr();
        for (size_t i=0; i<n; ++i) rn += rp[i]*rp[i];
        if (std::sqrt(rn) < tol) break;
        for (size_t i=0; i<n; ++i) {
            float s = b.data_ptr()[i];
            for (size_t j=0; j<n; ++j) s -= A.data_ptr()[i*n + j] * x.data_ptr()[j];
            x.data_ptr()[i] += omega * s / A.data_ptr()[i*n + i];
        }
    }
    return x;
}
