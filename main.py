import numpy as np


# Add two NumPy arrays element by element.
# This works only if both inputs are NumPy arrays.
def add(a, b):
    if not isinstance(a, np.ndarray) or not isinstance(b, np.ndarray):
        raise TypeError("Wrong type!")
    return a + b


# Multiply a NumPy array by a scalar (number).
# k should be a number, a should be a NumPy array.
def scal_mul(k, a):
    if not isinstance(a, np.ndarray) or not isinstance(k, (int, float)):
        raise TypeError("Wrong type!")
    return k * a


# Multiply two matrices using matrix multiplication rules.
# Shapes must be compatible.
def matr_mul(a, b):
    if not isinstance(a, np.ndarray) or not isinstance(b, np.ndarray):
        raise TypeError("Wrong type!")
    return a @ b


# Return the transpose of a matrix.
# Rows become columns and columns become rows.
def trp(a):
    if not isinstance(a, np.ndarray):
        raise TypeError("Wrong type!")
    return a.T


# Compute the inverse of a square matrix.
# The matrix must be invertible.
def inv(a):
    if not isinstance(a, np.ndarray):
        raise TypeError("Wrong type!")
    return np.linalg.inv(a)


# Find eigenvalues and eigenvectors of a matrix.
# Returns both as a tuple.
def eig(a):
    if not isinstance(a, np.ndarray):
        raise TypeError("Wrong type!")
    eigenvalues, eigenvectors = np.linalg.eig(a)
    return eigenvalues, eigenvectors


# Check if two vectors are orthogonal.
# If their dot product is zero, they are perpendicular.
def is_ort(a, b):
    if not isinstance(a, np.ndarray):
        raise TypeError("Wrong type!")
    return not bool(np.dot(a, b))


# Project vector a onto vector b.
# This gives the part of a that lies in the direction of b.
def proj(a, b):
    if not isinstance(a, np.ndarray) or not isinstance(b, np.ndarray):
        raise TypeError("Wrong type!")
    return (np.dot(a, b) / np.linalg.norm(b) ** 2) * b


# Perform Principal Component Analysis (PCA).
# The data is standardized, then reduced to n dimensions
# by keeping the most important directions (components).
def PCA(data, n):
    # Make each feature have mean 0 and standard deviation 1
    data_standardized = (data - data.mean(axis=0)) / data.std(axis=0)

    # Compute covariance matrix
    data_cov = np.cov(data_standardized, rowvar=False)

    # Find eigenvalues and eigenvectors
    eigenvalues, eigenvectors = np.linalg.eig(data_cov)

    # Sort components by importance (largest eigenvalues first)
    idx = eigenvalues.argsort()[::-1]
    eigenvectors = eigenvectors[:, idx]

    # Keep only the first n components
    w = eigenvectors[:, :n]

    # Project data into lower-dimensional space
    data_reduced = np.dot(data_standardized, w)

    return data_reduced


# Power Iteration algorithm.
# Used to approximate the largest eigenvalue and eigenvector
# of a matrix by repeated multiplication.
def power_iteration(A, num_iter=1000, tol=1e-9):
    n = A.shape[0]

    # Start with a random vector
    v = np.random.rand(n)
    v = v / np.linalg.norm(v)

    for _ in range(num_iter):
        w = A @ v
        v_new = w / np.linalg.norm(w)

        # Stop if the vector stops changing
        if np.linalg.norm(v_new - v) < tol:
            break
        v = v_new

    # Approximate eigenvalue using Rayleigh quotient
    lambda_approx = v.T @ A @ v
    return lambda_approx, v


# Gram–Schmidt process.
# Takes three vectors and makes them orthonormal.
# If they are already orthogonal, it returns them as is.
def gram_schmidt(a, b, c):
    if all((a.dot(b) == 0, a.dot(c) == 0, b.dot(c) == 0)):
        return a, b, c
    else:
        a_w = a
        b_w = (b.dot(a) / a.dot(a)) * b
        c_w = (c.dot(a) / a.dot(a)) * a - (c.dot(a) / c.dot(b_w)) * b_w

        # Normalize vectors
        a_f = a_w / np.linalg.norm(a_w)
        b_f = b_w / np.linalg.norm(b_w)
        c_f = c_w / np.linalg.norm(c_w)

        return a_f, b_f, c_f


# LU decomposition without pivoting.
# Splits matrix A into L (lower) and U (upper)
# such that A = L @ U.
def lu_decomposition(A):
    n = len(A)
    L = np.eye(n)
    U = A.copy().astype(float)

    for j in range(n):
        for i in range(j + 1, n):
            factor = U[i, j] / U[j, j]
            L[i, j] = factor
            U[i] = U[i] - factor * U[j]

    return L, U


# QR decomposition using Gram–Schmidt idea.
# A is written as A = Q @ R,
# where Q has orthonormal columns.
def qr_decomposition(A):
    rows, cols = A.shape
    Q = np.zeros((rows, cols))
    R = np.zeros((cols, cols))

    for j in range(cols):
        v = A[:, j]

        for i in range(j):
            R[i, j] = np.dot(Q[:, i], A[:, j])
            v = v - R[i, j] * Q[:, i]

        R[j, j] = np.linalg.norm(v)
        Q[:, j] = v / R[j, j]

    return Q, R


# Create a low-rank approximation of a matrix.
# Keeps only the top k singular values using SVD.
def low_rank_approx(A, k):
    U, s, Vt = np.linalg.svd(A, full_matrices=False)

    U_k = U[:, :k]
    s_k = np.diag(s[:k])
    Vt_k = Vt[:k, :]

    A_approx = np.dot(U_k, np.dot(s_k, Vt_k))
    return A_approx
