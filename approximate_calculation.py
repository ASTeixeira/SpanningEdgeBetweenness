"""Approximate Spanning Edge Betweenness without Julia.

This module replaces approximate_calculation.jl, which relied on the Julia
package Laplacians.jl and, in particular, on approxchol_lap.  Everything here
is built on NumPy/SciPy only.

The quantity computed is the same: the spanning edge betweenness of an edge
(u, v) of a connected graph is its effective resistance

    R(u, v) = (e_u - e_v)^T L^+ (e_u - e_v)

with L the graph Laplacian and L^+ its pseudo-inverse.  Two strategies are
available:

  exact   -- factorize the grounded Laplacian once and read every resistance
             out of its inverse.  Used for small components (up to
             EXACT_MAX_NODES vertices), where it is both faster than sampling
             and free of approximation error.

  approx  -- the Spielman-Srivastava estimator the Julia code implements: a
             Johnson-Lindenstrauss projection Q (k x m, Achlioptas entries
             +-sqrt(3/k) with probability 1/6 each, 0 otherwise) is applied to
             the incidence matrix B, the k systems L z_i = (Q B)_i are solved,
             and R(u, v) is estimated by ||z_u - z_v||^2.

The role played by approxchol_lap -- solving Laplacian systems -- is taken over
by LaplacianSolver below, which grounds one vertex per connected component (so
the matrix becomes symmetric positive definite) and then either factorizes it
directly (CHOLMOD if scikit-sparse is installed, SuperLU otherwise) or runs
preconditioned conjugate gradients (algebraic multigrid if pyamg is installed,
Jacobi otherwise).  Both are drop-in replacements for the
near-linear-time approximate Cholesky solver of Laplacians.jl; only the
constants change, not the values computed.
"""

import inspect

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.sparse.csgraph import connected_components


#: components with at most this many vertices are solved exactly
EXACT_MAX_NODES = 1000
#: accuracy of the Johnson-Lindenstrauss estimator.  The number of linear
#: systems to solve grows as 1/epsilon^2, so the 0.01 hard-coded in the Julia
#: version (~1.2e5 * log2(n) solves) is only affordable on toy graphs; pass
#: epsilon=0.01 explicitly to reproduce it.
DEFAULT_EPSILON = 0.1
#: residual tolerance requested from the iterative solver
DEFAULT_TOL = 1e-12
#: direct factorization is used up to this many vertices, CG above it
DIRECT_MAX_NODES = 50000
#: the random projection is generated in blocks of at most this many entries
MAX_BLOCK_ENTRIES = 4000000


def projection_dimension(nbr_nodes, epsilon=DEFAULT_EPSILON):
    """Number of random projections needed for a (1 +- epsilon) estimate."""
    scale = epsilon ** 2 / 2 - epsilon ** 3 / 3
    return max(1, int(round(6 * np.log2(max(nbr_nodes, 2)) / scale)))


def laplacian(adjacency):
    """Laplacian of a weighted adjacency matrix (the lap() of Laplacians.jl)."""
    A = sp.csc_matrix(adjacency, dtype=float)
    degrees = np.asarray(A.sum(axis=1)).ravel()
    return sp.diags(degrees) - A


class LaplacianSolver:
    """Solves L x = b for a (singular) graph Laplacian L.

    This is the replacement for approxchol_lap: one vertex per connected
    component is grounded, which makes the remaining submatrix positive
    definite, and the resulting system is factorized once and reused for every
    right hand side.  The returned potentials are zero on the grounded
    vertices, i.e. the solution is fixed within each component's null space;
    since only potential *differences* are used afterwards this is equivalent
    to applying the pseudo-inverse.
    """

    def __init__(self, matrix, method="auto", tol=DEFAULT_TOL, maxiter=None):
        L = sp.csc_matrix(matrix, dtype=float)
        L.eliminate_zeros()
        self.n = L.shape[0]
        self.tol = tol
        self.maxiter = maxiter

        # ground the first vertex of every connected component
        _, labels = connected_components(L, directed=False)
        _, first = np.unique(labels, return_index=True)
        grounded = np.zeros(self.n, dtype=bool)
        grounded[first] = True
        self.keep = np.flatnonzero(~grounded)
        self.reduced = L[self.keep][:, self.keep].tocsc()

        if method == "auto":
            method = "direct" if self.reduced.shape[0] <= DIRECT_MAX_NODES else "cg"
        self.method = method

        if method == "direct":
            self._setup_direct()
        elif method == "cg":
            self._setup_cg()
        else:
            raise ValueError("unknown method %r" % (method,))

    def _setup_direct(self):
        if self.reduced.shape[0] == 0:
            self._solve_reduced = lambda rhs: rhs
            return
        try:
            from sksparse.cholmod import cholesky

            factor = cholesky(self.reduced)
            self._solve_reduced = lambda rhs: factor(rhs)
        except ImportError:
            lu = spla.splu(self.reduced, permc_spec="MMD_AT_PLUS_A")
            self._solve_reduced = lu.solve

    def _setup_cg(self):
        # the preconditioner must be symmetric positive definite, otherwise CG
        # breaks down (an incomplete factorization with dropping is not)
        try:
            import pyamg

            preconditioner = pyamg.smoothed_aggregation_solver(
                self.reduced.tocsr()
            ).aspreconditioner()
        except ImportError:
            inverse_diagonal = 1.0 / self.reduced.diagonal()
            preconditioner = spla.LinearOperator(
                self.reduced.shape, matvec=lambda v: v * inverse_diagonal
            )

        # scipy renamed cg's tolerance argument in 1.12/1.14
        tol_kw = "rtol" if "rtol" in inspect.signature(spla.cg).parameters else "tol"

        def solve_reduced(rhs):
            rhs = np.atleast_2d(rhs.T).T
            out = np.empty_like(rhs)
            for j in range(rhs.shape[1]):
                kwargs = {tol_kw: self.tol, "M": preconditioner}
                if self.maxiter is not None:
                    kwargs["maxiter"] = self.maxiter
                x, info = spla.cg(self.reduced, rhs[:, j], **kwargs)
                if info > 0:
                    residual = np.linalg.norm(self.reduced @ x - rhs[:, j])
                    raise RuntimeError(
                        "conjugate gradients stopped after %d iterations with "
                        "residual %.3e" % (info, residual)
                    )
                out[:, j] = x
            return out

        self._solve_reduced = solve_reduced

    def solve(self, rhs):
        """Solve L x = rhs for one vector or for a matrix of column vectors."""
        rhs = np.asarray(rhs, dtype=float)
        vector = rhs.ndim == 1
        if vector:
            rhs = rhs[:, None]
        out = np.zeros((self.n, rhs.shape[1]))
        out[self.keep] = self._solve_reduced(rhs[self.keep])
        return out[:, 0] if vector else out

    def inverse(self):
        """Dense inverse of the grounded Laplacian, padded back to n x n."""
        size = self.keep.size
        dense = np.zeros((self.n, self.n))
        if size:
            dense[np.ix_(self.keep, self.keep)] = self._solve_reduced(np.eye(size))
        return dense


def exact_resistances(solver, sources, targets):
    """Effective resistances read off the inverse of the grounded Laplacian."""
    pinv = solver.inverse()
    return (
        pinv[sources, sources]
        + pinv[targets, targets]
        - 2 * pinv[sources, targets]
    )


def approximate_resistances(
    solver, incidence, nbr_edges, sources, targets, epsilon, seed=None
):
    """Spielman-Srivastava estimate of the effective resistances.

    Mirrors the Julia implementation, except that the k x nbr_edges projection
    matrix is never materialized: it is drawn in blocks of columns, and the
    squared norms are accumulated block by block.  Memory is therefore
    O(block * (nodes + edges)) instead of O(k * (nodes + edges)).
    """
    k = projection_dimension(incidence.shape[1], epsilon)
    value = np.sqrt(3.0) / np.sqrt(k)
    block = max(1, MAX_BLOCK_ENTRIES // max(nbr_edges, 1))
    rng = np.random.default_rng(seed)

    Bt = sp.csr_matrix(incidence).T.tocsr()
    accumulated = np.zeros(len(sources))

    done = 0
    while done < k:
        width = min(block, k - done)
        draw = rng.integers(0, 6, size=(nbr_edges, width))
        Qt = np.zeros((nbr_edges, width))
        Qt[draw == 0] = -value
        Qt[draw == 5] = value

        # (Q B)^T, i.e. one column per projection
        Z = solver.solve(Bt @ Qt)
        diff = Z[sources] - Z[targets]
        accumulated += np.einsum("ij,ij->i", diff, diff)
        done += width

    return accumulated


def spanning_edge_betweenness(
    adjacency,
    incidence,
    nbr_edges,
    edges,
    vgraph,
    epsilon=DEFAULT_EPSILON,
    method="auto",
    tol=DEFAULT_TOL,
    digits=2,
    exact_max_nodes=EXACT_MAX_NODES,
    seed=None,
):
    """Drop-in replacement for scipyCSC_to_julia of approximate_calculation.jl.

    Parameters are the ones the Julia function received: the adjacency matrix
    and the (edge x vertex) incidence matrix of the contracted graph, its
    number of edges, the list of edges to report, and the mapping from local
    indices to the identifiers used by the caller.

    Returns {(vgraph[u], vgraph[v]): value} exactly like the Julia version.
    """
    sources = np.fromiter((int(e[0]) for e in edges), dtype=np.intp, count=len(edges))
    targets = np.fromiter((int(e[1]) for e in edges), dtype=np.intp, count=len(edges))

    solver = LaplacianSolver(laplacian(adjacency), method=method, tol=tol)

    if solver.n <= exact_max_nodes:
        values = exact_resistances(solver, sources, targets)
    else:
        values = approximate_resistances(
            solver, incidence, nbr_edges, sources, targets, epsilon, seed=seed
        )

    vgraph = np.asarray(vgraph)
    return {
        (int(vgraph[u]), int(vgraph[v])): round(float(value), digits)
        for u, v, value in zip(sources, targets, values)
    }
