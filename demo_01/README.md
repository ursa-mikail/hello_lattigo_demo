# HEAAN (CKKS) Homomorphic Encryption

## Overview

HEAAN (Homomorphic Encryption for Arithmetic of Approximate Numbers), also known as CKKS after its inventors Cheon, Kim, Kim, and Song, allows computations to be performed **directly on encrypted data** — without ever decrypting it. The decrypted result matches (approximately) what you would have gotten operating on the raw numbers.

CKKS is a **leveled fully homomorphic** scheme, meaning it supports both addition and multiplication on ciphertexts, but the circuit depth (how many chained operations you can do) must be decided in advance. Each multiplication consumes part of the ciphertext's "budget". Once exhausted, no further operations are possible.

It is especially well suited to machine learning, signal processing, and statistical queries over private data — tasks that tolerate small rounding errors.

---

## Types of Homomorphic Encryption

| Type | Supports | Limit |
|---|---|---|
| Partially homomorphic | Add **or** multiply (not both) | Unlimited operations of one type |
| Somewhat homomorphic | Add and multiply | Small fixed number of operations |
| Leveled fully homomorphic | Add and multiply | Pre-determined circuit depth |
| Fully homomorphic | Add and multiply | Unlimited — but very slow |

CKKS is **leveled fully homomorphic**. It trades unlimited depth for practical speed.

---

## Phase 1 — System Setup

### Step 1: Choose Parameters

| Parameter | Meaning | Typical value |
|---|---|---|
| `logN` | Polynomial degree = 2^logN. Determines the number of plaintext slots. | 10–16 |
| `logQ` | Total ciphertext modulus in bits. This is your computation budget. | 30–60 |
| `levels` | Number of multiplications available before the budget runs out. | 5–10 |
| `scale` | Precision scaling factor. Higher = more accurate results, but consumes more budget. | logQ |
| `sigma` | Standard deviation of the encryption noise distribution (security parameter). | 3.19 |

To calculate the actual polynomial degree from `logN`:

```
n = 1 << logN   // e.g. logN=10 → n=1024
```

### Step 2: Generate Keys

- **Secret key (sk)** — kept private by the data owner.
- **Public key (pk)** — shared with anyone who needs to encrypt data.
- **Evaluation keys** — special keys that enable homomorphic multiplication without revealing sk.

---

## Phase 2 — Encryption

### Step 3: Encode (numbers → polynomial)

CKKS works with complex numbers packed into polynomial slots. Each number is scaled up to preserve precision, then the array is encoded into a single polynomial using the inverse FFT:

```
Original value:  3.14159
Scale up:        3.14159 × 2^scale  →  e.g. 3217
Encode to poly:  coefficients [3217, 0, 0, ...]
```

Multiple values can be packed into different slots of the same polynomial, enabling SIMD-style parallel computation.

### Step 4: Encrypt (polynomial → ciphertext)

Using the public key and Ring Learning With Errors (RLWE), the plaintext polynomial `m(x)` becomes a ciphertext pair `(c₀, c₁)`:

```
Random polynomial:  a(x)
Small error:        e(x)   ← intentional noise for security

c₀ = pk[0] × a(x) + m(x) + e(x)
c₁ = pk[1] × a(x)
```

The error `e(x)` is what makes the scheme secure — an attacker cannot separate the message from the noise without the secret key.

---

## Phase 3 — Homomorphic Operations

### Step 5: Addition

Adding two ciphertexts is component-wise polynomial addition. No key material needed:

```
(c₀, c₁) + (d₀, d₁) = (c₀ + d₀, c₁ + d₁)
```

Cost: cheap. Does not consume budget levels.

### Step 6: Multiplication

Multiplication is a three-part process.

**6a — Tensor product:**
Multiplying two 2-component ciphertexts produces a 3-component result:

```
(c₀, c₁) × (d₀, d₁) = (c₀d₀,  c₀d₁ + c₁d₀,  c₁d₁)
```

**6b — Relinearization:**
Using the evaluation keys, the 3-component result is collapsed back to 2 components:

```
(e₀, e₁, e₂)  →  relinearize  →  (e₀', e₁')
```

**6c — Rescaling:**
Multiplication doubles the scale of the ciphertext. Rescaling divides it back down and reduces the modulus by one level:

```
Before: scale = 2^40,  Q at level L
After:  scale = 2^20,  Q at level L-1
```

```
After multiplication: Values have grown too large
↓
Divide by the scaling factor (2^logP)
↓
Round to integers
↓
Reduce the ciphertext modulus (shrinks Q)
```

Each multiplication + rescale consumes one level from your budget. When levels reach zero, no further multiplications are possible.

Rescaling is like trimming excess precision to keep numbers manageable. Each rescaling reduces your "budget" (logQ decreases).

---

## Phase 4 — Decryption

### Step 7: Decrypt (ciphertext → polynomial)

Using the secret key to recover an approximate plaintext polynomial:

```
Ciphertext: (c₀, c₁)
Secret key: sk
↓
m(x) ≈ c₀ + c₁ × sk
↓
Result is a polynomial with scaled numbers
```

### Step 8: Decode (polynomial → numbers)

The polynomial is decoded (via FFT) back into an array of complex numbers, then divided by the scale to recover the original values:

```
Polynomial coefficient:  3217
Divide by scale:         3217 ÷ 1024  =  3.1416...
Result:                  ≈ 3.14159  (with small error)

Polynomial coefficients: [3217, 0, 0, 0]
↓
Divide by scaling factor: 3217 ÷ 1024 = 3.1416...
↓
Result: ≈ 3.14159 (with small error)
```

The small error is expected. It comes from 2 sources:
- The encryption noise added during Step 4.
- Rounding accumulated during rescaling in Step 6c.

## Summary
```
ENCRYPTION:
3.14.. → Scale (×1024) → 3217 → Encode to Polynomial → RLWE Encrypt → (c₀, c₁)

COMPUTATION:
(c₀, c₁) + (d₀, d₁) = (c₀+d₀, c₁+d₁)  [Addition]
(c₀, c₁) × (d₀, d₁) = Relinearize(c₀d₀, c₀d₁+c₁d₀, c₁d₁)  [Multiplication]
                    → Rescale (divide by 1024, shrink modulus)

DECRYPTION:
(c₀, c₁) → m = c₀ + c₁×sk → Decode → Divide by 1024 → ~3.14...
```

---

## Mathematical Foundation — Ring Learning With Errors (RLWE)

RLWE is the hard mathematical problem that makes CKKS secure.

### The polynomial ring

All operations take place inside a ring of polynomials:

```
R_q = Z[x] / (x^n + 1)
```

This means:
- Polynomials have integer coefficients.
- All coefficients are reduced modulo `q` (so they stay in range `[0, q-1]`).
- The polynomial degree is bounded: any term with power ≥ n is reduced modulo `(x^n + 1)`.

### Why reduce by (x^n + 1)?

In normal arithmetic, `15 mod 12 = 3` — numbers wrap around. The polynomial reduction does the same thing for polynomial degrees. Because `x^n ≡ -1` in this ring, any `x^n` term folds back in with a sign flip:

```
x^4 mod (x^4 + 1) = -1
```

This keeps polynomial degrees permanently bounded below `n`, making all operations finite and manageable.

### Creating the public polynomial A(x)

Alice and Bob first agree on `n` and `q`. Alice then generates a random polynomial:

```
A(x) = a_{n-1} x^{n-1} + ... + a_1 x + a_0
```

where each coefficient `aᵢ` is a random integer less than `q`. She then reduces it by `Φ(x) = x^n + 1`:

```
A(x) = A(x)  mod  (x^n + 1)
```

In Python:

```python
xN_1 = [1] + [0] * (n - 1) + [1]        # represents x^n + 1
A = np.floor(p.polydiv(A, xN_1)[1])      # keep only the remainder
```

`polydiv` returns `(quotient, remainder)`. We discard the quotient and floor the remainder to integers. The result is a polynomial with degree < n and integer coefficients.

### Where the security comes from

RLWE security relies on the fact that distinguishing:

```
(A(x),  A(x) × s(x) + e(x))      from      (A(x),  random)
```

is computationally intractable, even for quantum computers, when `e(x)` is a small-coefficient error polynomial and `s(x)` is the secret key. This is the Learning With Errors hardness assumption, extended to polynomial rings.

---

## Practical Considerations

### Computation budget

Each multiplication + rescale reduces the ciphertext modulus by one level:

```
Start:              Q = 2^logQ,   level = L
After 1 multiply:   Q reduced,    level = L-1
After L multiplies: Q exhausted,  no more multiplications possible
```

### Parameter selection guide

| Use case | logN | logQ | levels | Notes |
|---|---|---|---|---|
| Additions only | 10 | 30 | 1 | Minimal setup |
| A few multiplications | 12 | 40 | 3–4 | Suitable for simple statistics |
| Neural network inference | 14–15 | 50–60 | 6–10 | Requires careful depth planning |

### Advantages

- Supports real and complex numbers natively.
- Packing enables SIMD parallelism — encrypt an entire vector in one ciphertext.
- Approximate arithmetic is acceptable for ML, statistics, and signal processing.
- Post-quantum secure (RLWE hardness is quantum-resistant).

```
- Packing: One ciphertext can hold multiple numbers (like a vector), not just a single value. This is why logN determines "slots" - you can encrypt an entire array at once.

- Error is expected: Unlike traditional encryption where errors mean failure, in CKKS, small rounding errors are normal and acceptable. It's designed for approximate computations.

- Budget management: Each multiplication consumes rescaling operations. Once logQ becomes too small, no more multiplications are possible. This is why you must know your computation depth beforehand.

- Polynomials are the container: Everything is represented as polynomials with coefficients modulo Q. Operations are polynomial additions and multiplications modulo (xⁿ + 1).

This scheme is powerful because it can handle real and complex numbers efficiently, making it practical for real-world applications like encrypted machine learning.
```

### Limitations

- Results are approximate — not suitable for exact integer arithmetic.
- Circuit depth must be planned in advance.
- Ciphertexts are large (often megabytes per value).
- Relinearization is computationally expensive.

---

## Flow Summary

```
SETUP
  Choose logN, logQ, levels, scale, sigma
  Generate sk (private), pk (public), evaluation keys

ENCRYPT
  message "abc"
  → convert each char to complex number: 'a' = (97 + 0i)
  → encode array to polynomial (scaled by 2^scale)
  → RLWE encrypt with pk + small error → (c₀, c₁)

COMPUTE (on ciphertext, no decryption needed)
  Addition:       (c₀, c₁) + (d₀, d₁) = (c₀+d₀, c₁+d₁)
  Multiplication: tensor → relinearize → rescale → level drops by 1

DECRYPT
  m(x) ≈ c₀ + c₁ × sk
  → decode polynomial → divide by scale → round → recover 'a', 'b', 'c'
```

---

## References

- Cheon, Kim, Kim, Song — *Homomorphic Encryption for Arithmetic of Approximate Numbers* (2017): https://eprint.iacr.org/2016/421
- Lattigo library (Go implementation): https://github.com/ldsec/lattigo
- RLWE background: https://en.wikipedia.org/wiki/Ring_learning_with_errors
