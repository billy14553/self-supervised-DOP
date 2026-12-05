# ------------------------------------------------------------------------
#                           caltransfer utils
# by: Valeria Fonseca Diaz
#  ------------------------------------------------------------------------

import numpy as np
from scipy.linalg import eigh

def convex_relaxation(xs, xt):
        '''
        Convex relaxation of covariance difference.
         
        The convex relaxation computes the eigenvalue decomposition of the (symetric) covariance 
        difference matrix, inverts the signs of the negative eigenvalues and reconstructs it again. 
        It can be shown that this relaxation corresponds to an upper bound on the covariance difference
        btw. source and target domain (see ref.)
        
        Reference:
        * Ramin Nikzad-Langerodi, Werner Zellinger, Susanne Saminger-Platz and Bernhard Moser 
          "Domain-Invariant Regression under Beer-Lambert's Law" In Proc. International Conference
          on Machine Learning and Applications, Boca Raton FL 2019.
        
        Parameters
        ----------
        
        xs: numpy array (Ns x k)
            Source domain matrix
            
        xt: numpy array (Nt x k)
            Target domain matrix
            
        Returns
        -------
        
        D: numpy array (k x k)
            Covariance difference matrix
        
        '''
        
        # Preliminaries
        ns = np.shape(xs)[0]
        nt = np.shape(xt)[0]

        # Compute difference between source and target covariance matrices
        rot = (1/ns*xs.T@xs- 1/nt*xt.T@xt)
        rot = 0.5*(rot + rot.T)     # remove the asymmetry the two products leave behind

        lam, V = _eig_symmetric(rot, ns, nt, xs, xt)
        return (V * np.abs(lam)) @ V.T


def convex_relaxation_eig(xs, xt):
        '''Eigenpairs of the covariance difference, WITHOUT forming the k x k matrix.

        MODIFIED (see NOTICE in this directory). Returns (lambda, V) with
        rot = V diag(lambda) V^T and the convex relaxation D = V diag(|lambda|) V^T.
        Callers that only need D applied to a vector -- `caltransfer.dipals`, which
        solves (I + c D) w = w_pls -- should use this instead of `convex_relaxation`:
        forming D is O(k^3) and solving with it is another O(k^3), while the same answer
        costs O(k*r) from the factors (Woodbury). `convex_relaxation` is kept unchanged
        for anyone who wants the matrix itself.
        '''

        ns = np.shape(xs)[0]
        nt = np.shape(xt)[0]
        rot = (1/ns*xs.T@xs- 1/nt*xt.T@xt)
        rot = 0.5*(rot + rot.T)

        return _eig_symmetric(rot, ns, nt, xs, xt)


def _eig_symmetric(rot, ns, nt, xs, xt, tol=1e-10):
        '''Eigenpairs of the symmetric `rot`, by the cheapest exact route.

        Returns (eigenvalues ascending, eigenvectors as columns) exactly as
        `scipy.linalg.eigh(rot)` does, so the caller cannot tell the difference. The two
        routes below are the same mathematical object as `eigh(rot)`; only the cost
        changed, and both are exact rather than approximate:

          * ns+nt < k  ->  rot has rank <= ns+nt, so with k=700 and ns+nt=112 most of
            the spectrum is the null space, whose |0| contributes nothing to D or to
            (I + c D)^-1. Solve in an orthonormal basis of range([xs;xt]) instead:
            r x r instead of k x k.
          * otherwise  ->  driver="evd" (divide and conquer) instead of LAPACK's
            default 'evr'.
        '''

        k = np.shape(rot)[0]

        if ns + nt < k:

                # Orthonormal basis of range([xs; xt]) -- rot is a difference of two
                # Gram matrices built from exactly those rows, so it vanishes off it.
                C = np.vstack([xs/np.sqrt(ns), xt/np.sqrt(nt)])
                Uc, s, Vt = np.linalg.svd(C, full_matrices=False)
                Vr = Vt[s > tol*s[0]].T            # k x r, orthonormal

                # rot restricted to that basis: an r x r symmetric problem.
                Kr = Vr.T@rot@Vr
                Kr = 0.5*(Kr + Kr.T)
                lam_r, W = np.linalg.eigh(Kr)

                # Eigenvalues of rot are lam_r plus (k-r) exact zeros; the caller takes
                # |lambda|, so the zeros can simply be dropped rather than carried.
                return lam_r, Vr@W

        return eigh(rot, driver="evd")



 