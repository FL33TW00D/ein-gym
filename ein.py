import numpy as np


def mm():
    A = np.random.randint(low=0, high=10, size=(3, 3))
    print(A)
    B = np.random.randint(low=0, high=10, size=(3, 5))
    print(B)

    C = np.einsum("mk,kn->mn", A, B)
    print(C)
    print(f"MM matches: {np.allclose(C, np.matmul(A, B))}")


def op():
    # OUTER PRODUCT
    A = np.random.randint(low=0, high=10, size=(3,))
    print(A)
    B = np.random.randint(low=0, high=10, size=(5,))
    print(B)

    C = np.einsum("i,j->ij", A, B)
    print(C)


def ip():
    # inner product
    A = np.random.randint(low=0, high=10, size=(5,))
    print(A)
    B = np.random.randint(low=0, high=10, size=(5,))
    print(B)

    C = np.einsum("i,i->", A, B)
    print(C)


def mmt():
    print("------------------------------")
    A = np.random.randint(low=0, high=10, size=(4, 3, 2))
    print(A)
    B = np.random.randint(low=0, high=10, size=(4, 2, 3))
    print(B)

    mmt = "bmk,bkn->bnm"
    C = np.einsum(mmt, A, B)
    print(C)
    print(C.shape)

    matches = np.allclose(C, np.swapaxes(np.matmul(A, B), 1, 2))
    print(f"{mmt} matches: {matches}")


def frob_ns():
    # Frobenius norm squared - compute the sum of all squared elements in a matrix
    A = np.random.randint(low=0, high=10, size=(4, 3))
    C = np.einsum("ij,ij->", A, A)
    matches = np.allclose(C, np.sum(A**2))
    print(f"Frob matches: {matches}")


def attn_scores():
    # Attention-style scores - given queries (batch, heads, seq_q, dim) and keys (batch, heads, seq_k, dim), compute the dot-product attention scores (batch, heads, seq_q, seq_k)
    B, H, SQ, SK, D = 4, 32, 16, 16, 256
    q = np.random.randint(low=0, high=10, size=(B, H, SQ, D))
    k = np.random.randint(low=0, high=10, size=(B, H, SK, D))
    # bhsqd @ bhdsk -> bhsqsk
    #
    scores = np.einsum("bhqd,bhkd->bhqk", q, k)
    # NOTE: no softmax because this is just for einsum practice
    matches = np.allclose(scores, np.matmul(q, k.transpose(0, 1, 3, 2)))
    print(f"scores matches: {matches}")


attn_scores()


def attn_full():
    # 2 einsum required
    # Attention mechanism (full) — queries (b, h, s, d), keys (b, h, t, d), values (b, h, t, v). Compute the weighted output after Q@K^T is applied to V. (Two einsum calls or think about fusing them.)
    B, H, SQ, SK, D = 4, 32, 16, 16, 256
    q = np.random.randint(low=0, high=10, size=(B, H, SQ, D))
    k = np.random.randint(low=0, high=10, size=(B, H, SK, D))
    v = np.random.randint(low=0, high=10, size=(B, H, SK, D))

    scores = np.einsum("bhqd,bhkd->bhqk", q, k)

    # NOTE: no softmax because this is just for einsum practice
    # now we have scores, matmul them with v # BHSQSK @ BHSKD
    o = np.einsum("bhqk,bhkd -> bhqd", scores, v)

    scores = q @ k.transpose(0, 1, 3, 2)  # (B, H, S, T)
    ref = scores @ v  # (B, H, S, V)

    matches = np.allclose(o, ref)
    print(f"Einsum attn matches reference: {matches}")


attn_full()


def dist():
    # Pairwise distances squared — two point clouds (n, d) and (m, d) → compute (n, m) matrix of squared Euclidean distances using einsum for the dot product terms
    N, M, D = 4, 2, 3

    P1 = np.random.randint(low=0, high=10, size=(N, D))
    P2 = np.random.randint(low=0, high=10, size=(M, D))

    # Reference: ||a - b||^2 = ||a||^2 + ||b||^2 - 2*a·b

    p1_sq = np.einsum("nd,nd->n", P1, P1)[:, None]
    p2_sq = np.einsum("md,md->m", P2, P2)
    subb = np.einsum("nd,md->nm", P1, P2) * 2

    dist_sq = p1_sq + p2_sq - subb

    ref = (
        np.sum(P1**2, axis=1, keepdims=True)
        + np.sum(P2**2, axis=1, keepdims=False)
        - 2 * P1 @ P2.T
    )

    matches = np.allclose(dist_sq, ref)
    print(f"dist matches: {matches}")


dist()


def grouped_query_attention():
    # grouped query attention there is H // G, so if H=12 and G=2, then each 2 guys share a key
    B, H, S, D = 4, 32, 100, 256
    KVH = 16
    HPG = H // KVH

    q = np.random.randint(low=0, high=10, size=(B, H, S, D))
    k = np.random.randint(low=0, high=10, size=(B, KVH, S, D))
    v = np.random.randint(low=0, high=10, size=(B, KVH, S, D))

    # So the interesting thing here is:
    # We can do the following trickery to do GQA by itself
    # the key thing is to focus on the queries
    # We can reshape our Q: B,H,S,D -> B, KVH, HPG, S, D
    # so that's batch, groups, heads_per_group, seq, dim
    # so in our case, [4, 16, 2, S, D]
    # So this is 4 batches, 16 groups, 2 heads per group
    # Demonstrates the autobroadcasting in einsum

    # Pros of einsum:
    # 1. Semantically meaningful dim names interleaved with logic
    # Cons of einsum
    # 1. Easy to pump entropy per character too high, guy maintaining this groans when he reads it

    # Q.KT
    # [B,KVH,HPG,S,D] @ [B,KVH,1,D,S] ->

    scores = np.einsum("bkgsd,bktd->bkgst", q.reshape((B, KVH, HPG, S, D)), k)
    # NOTE: no softmax because this is just for einsum practice
    o = np.einsum("bkgst,bktd -> bkgsd", scores, v).reshape((B, H, S, D))

    # For the non einsum version, we do np.repeat, which is bad, memory usage
    k = np.repeat(k, 2, axis=1)
    v = np.repeat(v, 2, axis=1)

    scores = q @ k.transpose(0, 1, 3, 2)  # (B, H, S, T)
    ref = scores @ v  # (B, H, S, V)

    matches = np.allclose(o, ref)
    print(f"Einsum gqattn matches reference: {matches}")


grouped_query_attention()


def bilinear():
    I, J, K = 16, 32, 24

    x = np.random.randn(I)
    W = np.random.randn(I, J, K)
    y = np.random.randn(K)

    # Your einsum here
    # output = np.einsum("...", x, W, y)
    # Expected output shape: (J,)
    output = np.einsum("i,ijk,k -> j", x, W, y)

    # Reference
    ref = np.zeros(J)
    for j in range(J):
        ref[j] = x @ W[:, j, :] @ y

    matches = np.allclose(output, ref)
    print(f"Bilinear matches: {matches}")


bilinear()


def batched_bilinear():
    # Compute x^T W y for each batch element, where W is a 3D tensor.

    B, I, J, K = 8, 16, 32, 24

    x = np.random.randn(B, I)
    W = np.random.randn(I, J, K)
    y = np.random.randn(B, K)

    # Your einsum here
    # output = np.einsum("...", x, W, y)
    # Expected output shape: (B, J)
    output = np.einsum("bi,ijk,bk->bj", x, W, y)

    # Reference (loop version)
    ref = np.zeros((B, J))
    for b in range(B):
        for j in range(J):
            ref[b, j] = x[b] @ W[:, j, :] @ y[b]

    matches = np.allclose(output, ref)
    print(f"Batched bilinear matches: {matches}")


batched_bilinear()


def trace():
    D = 8

    x = np.random.randn(D, D)

    # sum of elements on main diagonal
    output = np.einsum("dd->", x)

    matches = np.allclose(output, np.trace(x))
    print(f"2D matrix trace matches: {matches}")


trace()


"""
Key insights for einsum
# 1. LHS of arrow is input arguments, separated by a comma
# 2. RHS of arrow is outputs, separated by a comma
# 3. Inputs are specified by their dimensions, labelled by letters
# 4. If you repeat index in input, then extract diag: e.g 'ii->i' extract diagonal 'ii->', extract diagonal, sum it
# 5. Dim missing from one input arg == broadcast e.g bkgsd,bktd->bkgst (2nd arg gets 1 inserted for g)
# 6. Reversed args in output vs input == transpose e.g ab -> ba
# 7. Dim missing from output arg == contraction
# 8. Repeated index in inputs == elementwise multiply e.g 'k,k->k' hadamard
"""
