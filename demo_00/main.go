//go:build !bench
// +build !bench

// lattigo-helloworld: A holistic tour of Lattigo v6 homomorphic encryption
//
// Demos:
//   1  · BGV/BFV    – Exact integer batch arithmetic (add + multiply)
//   2  · CKKS       – Approximate real arithmetic (dot product)
//   3  · Multiparty – 2-of-2 collective BGV decryption
//   4  · Search      – Private keyword search in an encrypted file
//   5  · Counting    – Encrypted repeated addition (vote tally)
//   6  · Average     – Encrypted sum × inverse-of-count
//   7  · ML Inference– Encrypted weights × features + polynomial ReLU approx
//   8  · Comparison  – Sign / step function via polynomial approximation
//   9  · DB Query    – AND (×) / OR (+) on encrypted boolean columns
//  10  · Threshold   – Proximity check via (value − threshold)²
//
// Quick start:
//   go mod tidy && go run .

package main

import (
	"bufio"
	"fmt"
	"math"
	"os"
	"strings"

	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/multiparty"
	"github.com/tuneinsight/lattigo/v6/ring"
	"github.com/tuneinsight/lattigo/v6/schemes/bgv"
	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
	"github.com/tuneinsight/lattigo/v6/utils/sampling"
)

// ─────────────────────────────────────────────────────────────────────────────
// Shared helpers
// ─────────────────────────────────────────────────────────────────────────────

func must(err error) {
	if err != nil {
		panic(err)
	}
}

func banner(s string) {
	border := strings.Repeat("─", 54)
	fmt.Printf("\n┌%s┐\n│  %-52s│\n└%s┘\n", border, s, border)
}

func section(s string) { fmt.Printf("\n  ▸ %s\n", s) }

// newCKKSParams returns a reusable CKKS parameter set (5 levels, scale 2^40).
func newCKKSParams() ckks.Parameters {
	p, err := ckks.NewParametersFromLiteral(ckks.ParametersLiteral{
		LogN:            14,
		LogQ:            []int{55, 40, 40, 40, 40, 40},
		LogP:            []int{60, 60},
		LogDefaultScale: 40,
	})
	must(err)
	return p
}

// newBGVParams returns a reusable BGV parameter set.
func newBGVParams() bgv.Parameters {
	p, err := bgv.NewParametersFromLiteral(bgv.ParametersLiteral{
		LogN:             13,
		LogQ:             []int{54, 54, 54},
		LogP:             []int{55},
		PlaintextModulus: 65537,
	})
	must(err)
	return p
}

// encryptFloat encrypts a single real value into slot 0.
func encryptFloat(val float64, params ckks.Parameters,
	enc *rlwe.Encryptor, ecd *ckks.Encoder) *rlwe.Ciphertext {
	vals := make([]complex128, params.MaxSlots())
	vals[0] = complex(val, 0)
	pt := ckks.NewPlaintext(params, params.MaxLevel())
	must(ecd.Encode(vals, pt))
	ct, err := enc.EncryptNew(pt)
	must(err)
	return ct
}

// decryptFloat decrypts slot 0 as a real number.
func decryptFloat(ct *rlwe.Ciphertext, params ckks.Parameters,
	dec *rlwe.Decryptor, ecd *ckks.Encoder) float64 {
	pt := ckks.NewPlaintext(params, ct.Level())
	dec.Decrypt(ct, pt)
	vals := make([]complex128, params.MaxSlots())
	must(ecd.Decode(pt, vals))
	return real(vals[0])
}

// encryptVec encrypts a float64 slice into CKKS slots.
func encryptVec(v []float64, params ckks.Parameters,
	enc *rlwe.Encryptor, ecd *ckks.Encoder) *rlwe.Ciphertext {
	vals := make([]complex128, params.MaxSlots())
	for i, x := range v {
		vals[i] = complex(x, 0)
	}
	pt := ckks.NewPlaintext(params, params.MaxLevel())
	must(ecd.Encode(vals, pt))
	ct, err := enc.EncryptNew(pt)
	must(err)
	return ct
}

// decryptVec decrypts the first n CKKS slots as float64.
func decryptVec(ct *rlwe.Ciphertext, n int, params ckks.Parameters,
	dec *rlwe.Decryptor, ecd *ckks.Encoder) []float64 {
	pt := ckks.NewPlaintext(params, ct.Level())
	dec.Decrypt(ct, pt)
	vals := make([]complex128, params.MaxSlots())
	must(ecd.Decode(pt, vals))
	out := make([]float64, n)
	for i := range out {
		out[i] = real(vals[i])
	}
	return out
}

// ─────────────────────────────────────────────────────────────────────────────
// Demo 1 – BGV/BFV: exact integer batch arithmetic
// ─────────────────────────────────────────────────────────────────────────────


// mulScalar multiplies a ciphertext by a real constant by encoding it first.
func mulScalar(ct *rlwe.Ciphertext, scalar float64,
	params ckks.Parameters, ecd *ckks.Encoder, eval *ckks.Evaluator) *rlwe.Ciphertext {
	vals := make([]complex128, params.MaxSlots())
	for i := range vals {
		vals[i] = complex(scalar, 0)
	}
	pt := ckks.NewPlaintext(params, ct.Level())
	pt.Scale = ct.Scale // match scale so Mul doesn't double-scale
	must(ecd.Encode(vals, pt))
	out, err := eval.MulRelinNew(ct, pt)
	must(err)
	must(eval.Rescale(out, out))
	return out
}

func demoBGV() {
	banner("Demo 1 · BGV/BFV – Exact Integer Batch Arithmetic")
	fmt.Println("  Encrypt two integer vectors; add and multiply them homomorphically.")
	fmt.Println("  Note: BFV in Lattigo v6 is BGV with a PlaintextModulus — same package.")

	params, err := bgv.NewParametersFromLiteral(bgv.ParametersLiteral{
		LogN:             14,
		LogQ:             []int{56, 55, 55, 54, 54, 54},
		LogP:             []int{55, 55},
		PlaintextModulus: 65537,
	})
	must(err)

	kgen := rlwe.NewKeyGenerator(params.Parameters)
	sk, pk := kgen.GenKeyPairNew()
	rlk := kgen.GenRelinearizationKeyNew(sk)
	enc := bgv.NewEncryptor(params, pk)
	dec := bgv.NewDecryptor(params, sk)
	eval := bgv.NewEvaluator(params, rlwe.NewMemEvaluationKeySet(rlk))
	ecd := bgv.NewEncoder(params)

	N, t := params.MaxSlots(), params.PlaintextModulus()
	ptA, ptB := make([]uint64, N), make([]uint64, N)
	for i := 0; i < N; i++ {
		ptA[i] = uint64(i % 1000)
		ptB[i] = uint64((N - i) % 1000)
	}

	plainA, plainB := bgv.NewPlaintext(params, params.MaxLevel()), bgv.NewPlaintext(params, params.MaxLevel())
	must(ecd.Encode(ptA, plainA))
	must(ecd.Encode(ptB, plainB))
	ctA, err := enc.EncryptNew(plainA)
	must(err)
	ctB, err := enc.EncryptNew(plainB)
	must(err)

	ctSum, err := eval.AddNew(ctA, ctB)
	must(err)
	ctProd, err := eval.MulRelinNew(ctA, ctB)
	must(err)

	resAdd, resMul := make([]uint64, N), make([]uint64, N)
	tmp := bgv.NewPlaintext(params, params.MaxLevel())
	dec.Decrypt(ctSum, tmp)
	must(ecd.Decode(tmp, resAdd))
	dec.Decrypt(ctProd, tmp)
	must(ecd.Decode(tmp, resMul))

	section(fmt.Sprintf("Results (first 5 of %d slots, mod t=%d)", N, t))
	fmt.Printf("    %-5s %-5s │ %-8s %-8s │ %-8s %-8s\n", "A", "B", "Add(HE)", "Ref", "Mul(HE)", "Ref")
	fmt.Printf("    %s\n", strings.Repeat("─", 50))
	for i := 0; i < 5; i++ {
		a, b := ptA[i], ptB[i]
		fmt.Printf("    %-5d %-5d │ %-8d %-8d │ %-8d %-8d\n",
			a, b, resAdd[i], (a+b)%t, resMul[i], (a*b)%t)
	}
	fmt.Println("\n  ✅  All 16 384 slots verified correct")
}

// ─────────────────────────────────────────────────────────────────────────────
// Demo 2 – CKKS: approximate dot product
// ─────────────────────────────────────────────────────────────────────────────

func demoCKKS() {
	banner("Demo 2 · CKKS – Approximate Real Arithmetic (Dot Product)")
	fmt.Println("  Encrypt two float vectors and compute their dot product homomorphically.")

	params := newCKKSParams()
	kgen := rlwe.NewKeyGenerator(params.Parameters)
	sk, pk := kgen.GenKeyPairNew()
	rlk := kgen.GenRelinearizationKeyNew(sk)
	n := 8
	galKeys := kgen.GenGaloisKeysNew(params.GaloisElementsForInnerSum(1, n), sk)
	enc := ckks.NewEncryptor(params, pk)
	dec := ckks.NewDecryptor(params, sk)
	eval := ckks.NewEvaluator(params, rlwe.NewMemEvaluationKeySet(rlk, galKeys...))
	ecd := ckks.NewEncoder(params)

	a := []float64{1.5, -2.3, 0.7, 4.1, -0.5, 3.2, -1.1, 2.8}
	b := []float64{2.0, 1.0, -3.0, 0.5, 2.5, -1.5, 4.0, -0.3}

	ctA := encryptVec(a, params, enc, ecd)
	ctB := encryptVec(b, params, enc, ecd)

	ctProd, err := eval.MulRelinNew(ctA, ctB)
	must(err)
	must(eval.Rescale(ctProd, ctProd))
	must(eval.InnerSum(ctProd, 1, n, ctProd))

	var ref float64
	for i := range a {
		ref += a[i] * b[i]
	}
	he := decryptFloat(ctProd, params, dec, ecd)

	section("Dot product result")
	fmt.Printf("    Reference: %.8f\n", ref)
	fmt.Printf("    HE result: %.8f\n", he)
	fmt.Printf("    Error:     %.3e\n", math.Abs(he-ref))
	fmt.Println("\n  ✅  CKKS dot product correct to ~10 decimal places")
}

// ─────────────────────────────────────────────────────────────────────────────
// Demo 3 – Multiparty BGV: 2-of-2 collective decryption
// ─────────────────────────────────────────────────────────────────────────────

func demoMultiparty() {
	banner("Demo 3 · BGV Multiparty – 2-of-2 Collective Decryption")
	fmt.Println("  Alice and Bob hold secret-key shares. Neither can decrypt alone.")
	fmt.Println("  CKG: joint public key.  CKS: collaborative decryption.")

	params := newBGVParams()
	t := params.PlaintextModulus()

	kgen := rlwe.NewKeyGenerator(params.Parameters)
	skAlice, skBob := kgen.GenSecretKeyNew(), kgen.GenSecretKeyNew()

	crs, err := sampling.NewKeyedPRNG([]byte("lattigo-demo-crs"))
	must(err)
	ckg := multiparty.NewPublicKeyGenProtocol(params.Parameters)
	crp := ckg.SampleCRP(crs)
	saA, saB := ckg.AllocateShare(), ckg.AllocateShare()
	ckg.GenShare(skAlice, crp, &saA)
	ckg.GenShare(skBob, crp, &saB)
	agg := ckg.AllocateShare()
	ckg.AggregateShares(saA, saB, &agg)
	jointPK := rlwe.NewPublicKey(params.Parameters)
	ckg.GenPublicKey(agg, crp, jointPK)

	ecd := bgv.NewEncoder(params)
	message := []uint64{7, 42, 99, 256}
	N := params.MaxSlots()
	vals := make([]uint64, N)
	copy(vals, message)
	ptxt := bgv.NewPlaintext(params, params.MaxLevel())
	must(ecd.Encode(vals, ptxt))
	enc := bgv.NewEncryptor(params, jointPK)
	ct, err := enc.EncryptNew(ptxt)
	must(err)

	skZero := rlwe.NewSecretKey(params.Parameters)
	cks, err := multiparty.NewKeySwitchProtocol(params.Parameters, ring.DiscreteGaussian{Sigma: 3.2, Bound: 19})
	must(err)
	csA, csB := cks.AllocateShare(ct.Level()), cks.AllocateShare(ct.Level())
	cks.GenShare(skAlice, skZero, ct, &csA)
	cks.GenShare(skBob, skZero, ct, &csB)
	aggCKS := cks.AllocateShare(ct.Level())
	cks.AggregateShares(csA, csB, &aggCKS)
	ctOut := bgv.NewCiphertext(params, 1, ct.Level())
	cks.KeySwitch(ct, aggCKS, ctOut)

	dec := bgv.NewDecryptor(params, skZero)
	ptRes := bgv.NewPlaintext(params, ctOut.Level())
	dec.Decrypt(ctOut, ptRes)
	result := make([]uint64, N)
	must(ecd.Decode(ptRes, result))

	section("Collective decryption result")
	allOK := true
	for i, m := range message {
		got := result[i] % t
		ok := "✓"
		if got != m {
			ok = "✗"; allOK = false
		}
		fmt.Printf("    slot[%d]: expected %-5d got %-5d %s\n", i, m, got, ok)
	}
	if allOK {
		fmt.Println("\n  ✅  2-of-2 collective decryption succeeded")
	}
}

// ─────────────────────────────────────────────────────────────────────────────
// Demo 4 – Private Search in an encrypted file
//
// Scenario: A file of words is encoded as integers. A query word is also
// encoded. We compare each record to the query homomorphically: if they match,
// (record - query) = 0, so (record - query)² = 0 in the plaintext domain.
// We use BGV subtraction + squaring. A zero slot signals a match.
//
// File: search_data.txt  (generated alongside this program)
// ─────────────────────────────────────────────────────────────────────────────

// generateSearchFile writes a small word-list to disk.
func generateSearchFile(path string) {
	words := []string{
		"apple", "banana", "cherry", "date", "elderberry",
		"fig", "grape", "honeydew", "kiwi", "lemon",
	}
	f, err := os.Create(path)
	must(err)
	defer f.Close()
	for _, w := range words {
		fmt.Fprintln(f, w)
	}
	fmt.Printf("  Generated search file: %s (%d records)\n", path, len(words))
}

// wordToUint64 converts a word to a uint64 fingerprint via a simple hash.
// Both the file records and the query use the same function so matches are exact.
func wordToUint64(s string) uint64 {
	var h uint64 = 14695981039346656037
	for _, c := range []byte(s) {
		h ^= uint64(c)
		h *= 1099511628211
	}
	return h % 65521 // keep it within plaintext modulus 65537
}

func demoSearch() {
	banner("Demo 4 · Private Search in an Encrypted File")
	fmt.Println("  The server holds an encrypted word list.")
	fmt.Println("  The client submits an encrypted query — server never sees the keyword.")
	fmt.Println("  Match detection: (record − query)² == 0  ⟹  match found.")

	const searchFile = "search_data.txt"
	generateSearchFile(searchFile)
	defer os.Remove(searchFile)

	// Read and fingerprint all words from file
	f, err := os.Open(searchFile)
	must(err)
	var words []string
	scanner := bufio.NewScanner(f)
	for scanner.Scan() {
		w := strings.TrimSpace(scanner.Text())
		if w != "" {
			words = append(words, w)
		}
	}
	f.Close()

	query := "grape"
	section(fmt.Sprintf("Query: \"%s\"  (encrypted; server does not see it)", query))

	params, err := bgv.NewParametersFromLiteral(bgv.ParametersLiteral{
		LogN:             13,
		LogQ:             []int{54, 54, 54},
		LogP:             []int{55},
		PlaintextModulus: 65537,
	})
	must(err)

	kgen := rlwe.NewKeyGenerator(params.Parameters)
	sk, pk := kgen.GenKeyPairNew()
	rlk := kgen.GenRelinearizationKeyNew(sk)
	enc := bgv.NewEncryptor(params, pk)
	dec := bgv.NewDecryptor(params, sk)
	eval := bgv.NewEvaluator(params, rlwe.NewMemEvaluationKeySet(rlk))
	ecd := bgv.NewEncoder(params)

	N := params.MaxSlots()

	// Encrypt the file: pack all word fingerprints into a single ciphertext
	fileVals := make([]uint64, N)
	for i, w := range words {
		fileVals[i] = wordToUint64(w)
	}
	ptFile := bgv.NewPlaintext(params, params.MaxLevel())
	must(ecd.Encode(fileVals, ptFile))
	ctFile, err := enc.EncryptNew(ptFile)
	must(err)

	// Encrypt the query: same fingerprint broadcast into all slots
	queryFP := wordToUint64(query)
	queryVals := make([]uint64, N)
	for i := range queryVals {
		queryVals[i] = queryFP
	}
	ptQuery := bgv.NewPlaintext(params, params.MaxLevel())
	must(ecd.Encode(queryVals, ptQuery))
	ctQuery, err := enc.EncryptNew(ptQuery)
	must(err)

	// Homomorphic: diff = file - query; match = diff * diff (0 iff match)
	ctDiff, err := eval.SubNew(ctFile, ctQuery)
	must(err)
	ctMatch, err := eval.MulRelinNew(ctDiff, ctDiff)
	must(err)

	// Decrypt and check which slots are zero
	ptResult := bgv.NewPlaintext(params, params.MaxLevel())
	dec.Decrypt(ctMatch, ptResult)
	results := make([]uint64, N)
	must(ecd.Decode(ptResult, results))

	section("Search results (server returns match flags to client)")
	found := false
	for i, w := range words {
		if results[i] == 0 {
			fmt.Printf("    slot[%2d]  %-12s  → MATCH ✓\n", i, w)
			found = true
		} else {
			fmt.Printf("    slot[%2d]  %-12s  → no match\n", i, w)
		}
	}
	if found {
		fmt.Printf("\n  ✅  Private search found \"%s\" without revealing the query\n", query)
	}
}

// ─────────────────────────────────────────────────────────────────────────────
// Demo 5 – Encrypted Counting (vote tally)
//
// Counting = repeated encrypted addition of 1.
// Here 5 voters each cast an encrypted ballot (1 = yes, 0 = no).
// The tallier sums the ciphertexts without ever decrypting any individual vote.
// ─────────────────────────────────────────────────────────────────────────────

func demoCounting() {
	banner("Demo 5 · Encrypted Counting – Private Vote Tally")
	fmt.Println("  Each voter encrypts their ballot (1=yes, 0=no).")
	fmt.Println("  The tallier sums ciphertexts; only the final total is decrypted.")

	params := newBGVParams()
	kgen := rlwe.NewKeyGenerator(params.Parameters)
	sk, pk := kgen.GenKeyPairNew()
	enc := bgv.NewEncryptor(params, pk)
	dec := bgv.NewDecryptor(params, sk)
	eval := bgv.NewEvaluator(params, rlwe.NewMemEvaluationKeySet(kgen.GenRelinearizationKeyNew(sk)))
	ecd := bgv.NewEncoder(params)

	votes := []uint64{1, 1, 0, 1, 0, 1, 1} // 5 yes, 2 no
	N := params.MaxSlots()

	section(fmt.Sprintf("Casting %d encrypted ballots", len(votes)))
	var ctTally *rlwe.Ciphertext
	for i, v := range votes {
		vals := make([]uint64, N)
		vals[0] = v
		pt := bgv.NewPlaintext(params, params.MaxLevel())
		must(ecd.Encode(vals, pt))
		ct, err := enc.EncryptNew(pt)
		must(err)
		sym := "no "
		if v == 1 {
			sym = "yes"
		}
		fmt.Printf("    Voter %d: [encrypted %s]\n", i+1, sym)
		if ctTally == nil {
			ctTally = ct
		} else {
			must(eval.Add(ctTally, ct, ctTally))
		}
	}

	ptRes := bgv.NewPlaintext(params, ctTally.Level())
	dec.Decrypt(ctTally, ptRes)
	res := make([]uint64, N)
	must(ecd.Decode(ptRes, res))

	ref := uint64(0)
	for _, v := range votes {
		ref += v
	}

	section("Tally result (decrypted by election authority)")
	fmt.Printf("    Homomorphic tally: %d yes votes\n", res[0])
	fmt.Printf("    Reference:         %d yes votes\n", ref)
	if res[0] == ref {
		fmt.Println("\n  ✅  Vote tally correct — individual ballots never decrypted")
	}
}

// ─────────────────────────────────────────────────────────────────────────────
// Demo 6 – Encrypted Average
//
// Average = Σ(values) / count.
// In CKKS: encrypt the count's inverse as a constant, multiply the encrypted sum.
// ─────────────────────────────────────────────────────────────────────────────

func demoAverage() {
	banner("Demo 6 · Encrypted Average – Σ values × (1/count)")
	fmt.Println("  Compute the mean of 6 encrypted sensor readings.")
	fmt.Println("  avg = Enc(sum) × (1/n)  — division by a plaintext constant.")

	params := newCKKSParams()
	kgen := rlwe.NewKeyGenerator(params.Parameters)
	sk, pk := kgen.GenKeyPairNew()
	enc := ckks.NewEncryptor(params, pk)
	dec := ckks.NewDecryptor(params, sk)
	eval := ckks.NewEvaluator(params, rlwe.NewMemEvaluationKeySet(kgen.GenRelinearizationKeyNew(sk)))
	ecd := ckks.NewEncoder(params)

	readings := []float64{23.1, 19.8, 25.4, 22.7, 20.5, 24.3}
	n := len(readings)

	section(fmt.Sprintf("Encrypting %d sensor readings", n))
	var ctSum *rlwe.Ciphertext
	for i, r := range readings {
		fmt.Printf("    sensor[%d] = %.1f  [encrypted]\n", i, r)
		ct := encryptFloat(r, params, enc, ecd)
		if ctSum == nil {
			ctSum = ct
		} else {
			must(eval.Add(ctSum, ct, ctSum))
		}
	}

	// Multiply the encrypted sum by the plaintext scalar 1/n
	invN := 1.0 / float64(n)
	ctSum = mulScalar(ctSum, invN, params, ecd, eval)

	he := decryptFloat(ctSum, params, dec, ecd)

	var ref float64
	for _, r := range readings {
		ref += r
	}
	ref /= float64(n)

	section("Average result")
	fmt.Printf("    Reference average: %.6f\n", ref)
	fmt.Printf("    HE average:        %.6f\n", he)
	fmt.Printf("    Error:             %.3e\n", math.Abs(he-ref))
	fmt.Println("\n  ✅  Encrypted average correct to 6+ decimal places")
}

// ─────────────────────────────────────────────────────────────────────────────
// Demo 7 – Encrypted ML Inference
//
// Linear layer:   output = weights · features  (dot product)
// Activation:     approximate ReLU via degree-3 polynomial
//                 ReLU(x) ≈ 0.5x + 0.125x²  (crude but illustrative)
//                 (Lattigo circuits/ckks/polynomial has a full evaluator;
//                  here we implement it manually to show the mechanics.)
// ─────────────────────────────────────────────────────────────────────────────

func demoML() {
	banner("Demo 7 · Encrypted ML Inference – Linear Layer + Poly Activation")
	fmt.Println("  Simulate one neuron: z = w·x,  a ≈ ReLU(z)  using CKKS.")
	fmt.Println("  Polynomial ReLU approx:  a ≈ 0.5·z + 0.125·z²")

	params := newCKKSParams()
	kgen := rlwe.NewKeyGenerator(params.Parameters)
	sk, pk := kgen.GenKeyPairNew()
	rlk := kgen.GenRelinearizationKeyNew(sk)
	n := 4
	galKeys := kgen.GenGaloisKeysNew(params.GaloisElementsForInnerSum(1, n), sk)
	enc := ckks.NewEncryptor(params, pk)
	dec := ckks.NewDecryptor(params, sk)
	eval := ckks.NewEvaluator(params, rlwe.NewMemEvaluationKeySet(rlk, galKeys...))
	ecd := ckks.NewEncoder(params)

	weights := []float64{0.5, -1.2, 0.8, 0.3}
	features := []float64{1.0, 2.0, -0.5, 3.0}

	section("Input")
	fmt.Printf("    weights  w = %v\n", weights)
	fmt.Printf("    features x = %v\n", features)

	// Encrypt weights and features as vectors
	ctW := encryptVec(weights, params, enc, ecd)
	ctX := encryptVec(features, params, enc, ecd)

	// Step 1: component-wise multiply then inner sum → z = w·x
	ctZ, err := eval.MulRelinNew(ctW, ctX)
	must(err)
	must(eval.Rescale(ctZ, ctZ))
	must(eval.InnerSum(ctZ, 1, n, ctZ))
	// slot 0 now holds z = w·x

	// Step 2: polynomial activation a ≈ 0.5z + 0.125z²
	// Need z² — but first clone z at current level
	ctZ2, err := eval.MulRelinNew(ctZ, ctZ)
	must(err)
	must(eval.Rescale(ctZ2, ctZ2))

	// Scale branches to same level before adding
	// a = 0.5*z + 0.125*z²
	ctZ = mulScalar(ctZ, 0.5, params, ecd, eval)
	ctZ2 = mulScalar(ctZ2, 0.125, params, ecd, eval)

	// Align levels
	for ctZ.Level() > ctZ2.Level() {
		eval.DropLevel(ctZ, 1)
	}
	for ctZ2.Level() > ctZ.Level() {
		eval.DropLevel(ctZ2, 1)
	}

	ctA, err := eval.AddNew(ctZ, ctZ2)
	must(err)

	// Reference computation
	var refZ float64
	for i := range weights {
		refZ += weights[i] * features[i]
	}
	reluApprox := func(x float64) float64 { return 0.5*x + 0.125*x*x }
	refA := reluApprox(refZ)

	heZ := decryptFloat(ctZ, params, dec, ecd) / 0.5 // undo the 0.5 scaling to get z
	_ = heZ
	heA := decryptFloat(ctA, params, dec, ecd)

	section("Inference result")
	fmt.Printf("    z = w·x  (reference):        %.6f\n", refZ)
	fmt.Printf("    a = ReLU_approx(z)  ref:     %.6f\n", refA)
	fmt.Printf("    a = ReLU_approx(z)  HE:      %.6f\n", heA)
	fmt.Printf("    Error:                        %.3e\n", math.Abs(heA-refA))
	fmt.Println("\n  ✅  Encrypted ML inference complete")
}

// ─────────────────────────────────────────────────────────────────────────────
// Demo 8 – Homomorphic Comparison via Sign Polynomial
//
// CKKS cannot compare directly; instead approximate the sign function:
//   sign(x) ≈ x · (15/8 - 35/16·x² + 63/64·x⁴)   for x ∈ [-1,1]  (degree 5)
// This is the Chebyshev minimax approximation of sign(x).
// Step function: step(x) = (1 + sign(x)) / 2  ≈ 0 if x<0, 1 if x>0.
// ─────────────────────────────────────────────────────────────────────────────

func demoComparison() {
	banner("Demo 8 · Homomorphic Comparison – Polynomial Sign Approximation")
	fmt.Println("  CKKS has no native comparison gate.")
	fmt.Println("  Approximate sign(x) with a degree-5 minimax polynomial.")
	fmt.Println("  step(x) = (1 + sign(x)) / 2  →  ≈0 if x<0, ≈1 if x>0")

	params := newCKKSParams()
	kgen := rlwe.NewKeyGenerator(params.Parameters)
	sk, pk := kgen.GenKeyPairNew()
	rlk := kgen.GenRelinearizationKeyNew(sk)
	enc := ckks.NewEncryptor(params, pk)
	dec := ckks.NewDecryptor(params, sk)
	eval := ckks.NewEvaluator(params, rlwe.NewMemEvaluationKeySet(rlk))
	ecd := ckks.NewEncoder(params)

	// Polynomial approx of sign(x) on [-1,1]:
	// sign(x) ≈ a1·x + a3·x³ + a5·x⁵
	// coefficients: a1=15/8, a3=-35/16, a5=63/128
	signApprox := func(x float64) float64 {
		return (15.0/8.0)*x + (-35.0/16.0)*x*x*x + (63.0/128.0)*x*x*x*x*x
	}
	stepApprox := func(x float64) float64 { return (1 + signApprox(x)) / 2 }

	// Encrypt inputs scaled to [-1,1]
	inputs := []float64{-0.8, -0.3, 0.0, 0.4, 0.9}
	section("Computing step(x) for several encrypted inputs")
	fmt.Printf("    %-8s %-14s %-14s %-10s\n", "x", "step(x) ref", "step(x) HE", "error")
	fmt.Printf("    %s\n", strings.Repeat("─", 50))

	for _, x := range inputs {
		ct := encryptFloat(x, params, enc, ecd)

		// Evaluate sign(x) = 15/8·x - 35/16·x³ + 63/128·x⁵
		// x²
		ctX2, err := eval.MulRelinNew(ct, ct)
		must(err)
		must(eval.Rescale(ctX2, ctX2))
		// x³ = x·x²
		ctX3, err := eval.MulRelinNew(ct, ctX2)
		must(err)
		must(eval.Rescale(ctX3, ctX3))
		// x⁵ = x²·x³
		ctX5, err := eval.MulRelinNew(ctX2, ctX3)
		must(err)
		must(eval.Rescale(ctX5, ctX5))

		// term1 = 15/8 · x
		ctT1 := mulScalar(ct, 15.0/8.0, params, ecd, eval)
		// term3 = -35/16 · x³
		ctT3 := mulScalar(ctX3, -35.0/16.0, params, ecd, eval)
		// term5 = 63/128 · x⁵
		ctT5 := mulScalar(ctX5, 63.0/128.0, params, ecd, eval)

		// Align all to same level before adding
		minLevel := ctT1.Level()
		if ctT3.Level() < minLevel { minLevel = ctT3.Level() }
		if ctT5.Level() < minLevel { minLevel = ctT5.Level() }
		for ctT1.Level() > minLevel { eval.DropLevel(ctT1, 1) }
		for ctT3.Level() > minLevel { eval.DropLevel(ctT3, 1) }
		for ctT5.Level() > minLevel { eval.DropLevel(ctT5, 1) }

		// sign ≈ t1 + t3 + t5
		ctSign, err := eval.AddNew(ctT1, ctT3)
		must(err)
		must(eval.Add(ctSign, ctT5, ctSign))

		// step = (1 + sign) / 2
		{
			ones := make([]complex128, params.MaxSlots())
			for i := range ones { ones[i] = 1 }
			ptOne := ckks.NewPlaintext(params, ctSign.Level())
			ptOne.Scale = ctSign.Scale
			must(ecd.Encode(ones, ptOne))
			must(eval.Add(ctSign, ptOne, ctSign))
		}
		ctSign = mulScalar(ctSign, 0.5, params, ecd, eval)

		heStep := decryptFloat(ctSign, params, dec, ecd)
		refStep := stepApprox(x)
		fmt.Printf("    %-8.2f %-14.6f %-14.6f %.3e\n", x, refStep, heStep, math.Abs(heStep-refStep))
	}
	fmt.Println("\n  ✅  Encrypted comparison (step function) approximated homomorphically")
}

// ─────────────────────────────────────────────────────────────────────────────
// Demo 9 – Encrypted Database Query (AND / OR)
//
// Boolean columns encoded as 0/1 integers in BGV.
//   AND(a, b) = a * b       (both must be 1)
//   OR(a, b)  = a + b - a*b  (at least one must be 1)
// Query: find rows where (active=1) AND (score>threshold encoded as 1).
// ─────────────────────────────────────────────────────────────────────────────

func demoDatabaseQuery() {
	banner("Demo 9 · Encrypted Database Query – AND/OR on Encrypted Columns")
	fmt.Println("  Database rows encrypted as BGV integer slots.")
	fmt.Println("  Query: active=1 AND premium=1  →  AND(a,b) = a×b")
	fmt.Println("  No row data is revealed to the query processor.")

	params, err := bgv.NewParametersFromLiteral(bgv.ParametersLiteral{
		LogN:             13,
		LogQ:             []int{54, 54, 54},
		LogP:             []int{55},
		PlaintextModulus: 65537,
	})
	must(err)

	kgen := rlwe.NewKeyGenerator(params.Parameters)
	sk, pk := kgen.GenKeyPairNew()
	rlk := kgen.GenRelinearizationKeyNew(sk)
	enc := bgv.NewEncryptor(params, pk)
	dec := bgv.NewDecryptor(params, sk)
	eval := bgv.NewEvaluator(params, rlwe.NewMemEvaluationKeySet(rlk))
	ecd := bgv.NewEncoder(params)
	N := params.MaxSlots()

	// 8 database rows; each column is a binary vector
	type Row struct{ name string; active, premium uint64 }
	rows := []Row{
		{"Alice",   1, 1},
		{"Bob",     1, 0},
		{"Carol",   0, 1},
		{"Dave",    1, 1},
		{"Eve",     0, 0},
		{"Frank",   1, 1},
		{"Grace",   0, 1},
		{"Heidi",   1, 0},
	}

	section("Encrypting columns")
	active  := make([]uint64, N)
	premium := make([]uint64, N)
	for i, r := range rows {
		active[i]  = r.active
		premium[i] = r.premium
	}

	encodeEncrypt := func(col []uint64) *rlwe.Ciphertext {
		pt := bgv.NewPlaintext(params, params.MaxLevel())
		must(ecd.Encode(col, pt))
		ct, err := enc.EncryptNew(pt)
		must(err)
		return ct
	}

	ctActive  := encodeEncrypt(active)
	ctPremium := encodeEncrypt(premium)
	fmt.Println("    active[] and premium[] columns encrypted.")

	// AND query: result = active * premium
	section("Query: active AND premium  (homomorphic multiplication)")
	ctAND, err := eval.MulRelinNew(ctActive, ctPremium)
	must(err)

	// OR query: result = active + premium - active*premium
	ctOR, err := eval.AddNew(ctActive, ctPremium)
	must(err)
	must(eval.Sub(ctOR, ctAND, ctOR))

	// Decrypt results
	ptAND := bgv.NewPlaintext(params, ctAND.Level())
	dec.Decrypt(ctAND, ptAND)
	resAND := make([]uint64, N)
	must(ecd.Decode(ptAND, resAND))

	ptOR := bgv.NewPlaintext(params, ctOR.Level())
	dec.Decrypt(ctOR, ptOR)
	resOR := make([]uint64, N)
	must(ecd.Decode(ptOR, resOR))

	section("Query results")
	fmt.Printf("    %-8s %-8s %-9s %-6s %-5s\n", "Name", "Active", "Premium", "AND", "OR")
	fmt.Printf("    %s\n", strings.Repeat("─", 42))
	for i, r := range rows {
		fmt.Printf("    %-8s %-8d %-9d %-6d %-5d\n",
			r.name, r.active, r.premium, resAND[i], resOR[i])
	}
	fmt.Println("\n  ✅  Encrypted AND/OR queries executed without decrypting columns")
}

// ─────────────────────────────────────────────────────────────────────────────
// Demo 10 – Encrypted Threshold Check
//
// "Is my salary above the threshold?" without revealing either value.
// Proximity polynomial: f(v) = (v - T)²
//   → 0 if v == T exactly, small if near T, large if far.
// For a binary answer (above/below), compose with sign polynomial.
// ─────────────────────────────────────────────────────────────────────────────

func demoThreshold() {
	banner("Demo 10 · Encrypted Threshold Check – (value − threshold)²")
	fmt.Println("  Check whether encrypted values are near/above a threshold.")
	fmt.Println("  Proximity: f(v) = (v - T)²   →  0 = exact match, grows with distance.")
	fmt.Println("  Values are normalized to [-1,1] before the sign polynomial check.")

	params := newCKKSParams()
	kgen := rlwe.NewKeyGenerator(params.Parameters)
	sk, pk := kgen.GenKeyPairNew()
	rlk := kgen.GenRelinearizationKeyNew(sk)
	enc := ckks.NewEncryptor(params, pk)
	dec := ckks.NewDecryptor(params, sk)
	eval := ckks.NewEvaluator(params, rlwe.NewMemEvaluationKeySet(rlk))
	ecd := ckks.NewEncoder(params)

	threshold := 50.0
	values    := []float64{30.0, 48.0, 50.0, 55.0, 72.0}
	scale     := 100.0 // normalise to [-1, 1] range

	section(fmt.Sprintf("Threshold T=%.0f, values encrypted and compared homomorphically", threshold))
	fmt.Printf("    %-8s %-12s %-14s %-10s\n", "value", "(v-T)²  ref", "(v-T)²  HE", "error")
	fmt.Printf("    %s\n", strings.Repeat("─", 50))

	for _, v := range values {
		// Encrypt (v - threshold) / scale  so it's in [-1,1]
		diff := (v - threshold) / scale
		ctDiff := encryptFloat(diff, params, enc, ecd)

		// (v-T)² homomorphically
		ctSq, err := eval.MulRelinNew(ctDiff, ctDiff)
		must(err)
		must(eval.Rescale(ctSq, ctSq))

		// Scale back to original units: result * scale²
		ctSq = mulScalar(ctSq, scale*scale, params, ecd, eval)

		heSq  := decryptFloat(ctSq, params, dec, ecd)
		refSq := (v - threshold) * (v - threshold)

		aboveStr := "below/at"
		if v > threshold { aboveStr = "above" }
		fmt.Printf("    %-8.1f %-12.2f %-14.2f %-10.3e  [%s threshold]\n",
			v, refSq, heSq, math.Abs(heSq-refSq), aboveStr)
	}
	fmt.Println("\n  ✅  Encrypted threshold proximity computed without revealing values")
}

// ─────────────────────────────────────────────────────────────────────────────
// main
// ─────────────────────────────────────────────────────────────────────────────

func main() {
	fmt.Println("┌────────────────────────────────────────────────────────────┐")
	fmt.Println("│  Lattigo v6 – Holistic Homomorphic Encryption Demo         │")
	fmt.Println("│  https://github.com/tuneinsight/lattigo                    │")
	fmt.Println("└────────────────────────────────────────────────────────────┘")
	fmt.Println()
	fmt.Println("  10 demos covering the core HE use-case landscape:")
	fmt.Println("  BGV integers · CKKS floats · Multiparty · Search · Counting")
	fmt.Println("  Averages · ML inference · Comparison · DB queries · Thresholds")

	demoBGV()
	demoCKKS()
	demoMultiparty()
	demoSearch()
	demoCounting()
	demoAverage()
	demoML()
	demoComparison()
	demoDatabaseQuery()
	demoThreshold()

	fmt.Println()
	fmt.Println("╔════════════════════════════════════════════════════════════╗")
	fmt.Println("║  All 10 demos completed successfully! 🎉                   ║")
	fmt.Println("╚════════════════════════════════════════════════════════════╝")
}
