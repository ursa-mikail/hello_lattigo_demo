//go:build bench
// +build bench

// lattigo-bench: Timing benchmarks for all 10 HE demos.
//
// Measures wall-clock latency per operation, then reports:
//   min, p50, p95, p99, max, mean, stddev
//
// Run with:
//   go run -tags bench .
//
// Tweak BENCH_ITERS env var to change iteration count (default: 20).
// Example:
//   BENCH_ITERS=50 go run -tags bench .

package main

import (
	//"bufio"
	"fmt"
	"math"
	"os"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/multiparty"
	"github.com/tuneinsight/lattigo/v6/ring"
	"github.com/tuneinsight/lattigo/v6/schemes/bgv"
	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
	"github.com/tuneinsight/lattigo/v6/utils/sampling"
)

// ─────────────────────────────────────────────────────────────────────────────
// Timing infrastructure
// ─────────────────────────────────────────────────────────────────────────────

type Stats struct {
	Name   string
	N      int
	Min    time.Duration
	Max    time.Duration
	Mean   time.Duration
	StdDev time.Duration
	P50    time.Duration
	P95    time.Duration
	P99    time.Duration
}

func computeStats(name string, samples []time.Duration) Stats {
	n := len(samples)
	sorted := make([]time.Duration, n)
	copy(sorted, samples)
	sort.Slice(sorted, func(i, j int) bool { return sorted[i] < sorted[j] })

	var sum float64
	for _, s := range sorted {
		sum += float64(s)
	}
	mean := sum / float64(n)

	var variance float64
	for _, s := range sorted {
		d := float64(s) - mean
		variance += d * d
	}
	variance /= float64(n)

	percentile := func(p float64) time.Duration {
		idx := int(math.Ceil(p/100.0*float64(n))) - 1
		if idx < 0 {
			idx = 0
		}
		if idx >= n {
			idx = n - 1
		}
		return sorted[idx]
	}

	return Stats{
		Name:   name,
		N:      n,
		Min:    sorted[0],
		Max:    sorted[n-1],
		Mean:   time.Duration(mean),
		StdDev: time.Duration(math.Sqrt(variance)),
		P50:    percentile(50),
		P95:    percentile(95),
		P99:    percentile(99),
	}
}

func printStats(s Stats) {
	fmt.Printf("  %-42s  n=%-4d\n", s.Name, s.N)
	fmt.Printf("    min=%-10s  mean=%-10s  max=%-10s  stddev=%s\n",
		s.Min.Round(time.Microsecond),
		s.Mean.Round(time.Microsecond),
		s.Max.Round(time.Microsecond),
		s.StdDev.Round(time.Microsecond))
	fmt.Printf("    p50=%-10s  p95=%-10s   p99=%s\n\n",
		s.P50.Round(time.Microsecond),
		s.P95.Round(time.Microsecond),
		s.P99.Round(time.Microsecond))
}

// measure runs fn `iters` times, records wall-clock durations, returns stats.
func measure(name string, iters int, fn func()) Stats {
	samples := make([]time.Duration, iters)
	for i := 0; i < iters; i++ {
		t0 := time.Now()
		fn()
		samples[i] = time.Since(t0)
	}
	return computeStats(name, samples)
}

// allStats accumulates results for the final summary table.
var allStats []Stats

func run(name string, iters int, fn func()) {
	fmt.Printf("  benchmarking: %s ...\n", name)
	s := measure(name, iters, fn)
	allStats = append(allStats, s)
	printStats(s)
}

func banner(s string) {
	border := strings.Repeat("─", 54)
	fmt.Printf("\n┌%s┐\n│  %-52s│\n└%s┘\n\n", border, s, border)
}

// ─────────────────────────────────────────────────────────────────────────────
// Shared helpers (same as main.go)
// ─────────────────────────────────────────────────────────────────────────────

func must(err error) {
	if err != nil {
		panic(err)
	}
}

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

func decryptFloat(ct *rlwe.Ciphertext, params ckks.Parameters,
	dec *rlwe.Decryptor, ecd *ckks.Encoder) float64 {
	pt := ckks.NewPlaintext(params, ct.Level())
	dec.Decrypt(ct, pt)
	vals := make([]complex128, params.MaxSlots())
	must(ecd.Decode(pt, vals))
	return real(vals[0])
}

func mulScalar(ct *rlwe.Ciphertext, scalar float64,
	params ckks.Parameters, ecd *ckks.Encoder, eval *ckks.Evaluator) *rlwe.Ciphertext {
	vals := make([]complex128, params.MaxSlots())
	for i := range vals {
		vals[i] = complex(scalar, 0)
	}
	pt := ckks.NewPlaintext(params, ct.Level())
	pt.Scale = ct.Scale
	must(ecd.Encode(vals, pt))
	out, err := eval.MulRelinNew(ct, pt)
	must(err)
	must(eval.Rescale(out, out))
	return out
}

func wordToUint64(s string) uint64 {
	var h uint64 = 14695981039346656037
	for _, c := range []byte(s) {
		h ^= uint64(c)
		h *= 1099511628211
	}
	return h % 65521
}

// ─────────────────────────────────────────────────────────────────────────────
// Benchmark functions
// Each sets up keys ONCE, then times only the HE operations.
// ─────────────────────────────────────────────────────────────────────────────

func benchBGV(iters int) {
	banner("Bench 1 · BGV/BFV – Key Setup + Encrypt + Add + Mul")

	params, err := bgv.NewParametersFromLiteral(bgv.ParametersLiteral{
		LogN: 14, LogQ: []int{56, 55, 55, 54, 54, 54},
		LogP: []int{55, 55}, PlaintextModulus: 65537,
	})
	must(err)

	N := params.MaxSlots()
	ptA, ptB := make([]uint64, N), make([]uint64, N)
	for i := 0; i < N; i++ {
		ptA[i] = uint64(i % 1000)
		ptB[i] = uint64((N - i) % 1000)
	}

	run("BGV KeyGen (sk+pk+rlk)", iters, func() {
		kgen := rlwe.NewKeyGenerator(params.Parameters)
		sk, _ := kgen.GenKeyPairNew()
		kgen.GenRelinearizationKeyNew(sk)
	})

	kgen := rlwe.NewKeyGenerator(params.Parameters)
	sk, pk := kgen.GenKeyPairNew()
	rlk := kgen.GenRelinearizationKeyNew(sk)
	enc := bgv.NewEncryptor(params, pk)
	dec := bgv.NewDecryptor(params, sk)
	eval := bgv.NewEvaluator(params, rlwe.NewMemEvaluationKeySet(rlk))
	ecd := bgv.NewEncoder(params)

	plainA := bgv.NewPlaintext(params, params.MaxLevel())
	plainB := bgv.NewPlaintext(params, params.MaxLevel())
	must(ecd.Encode(ptA, plainA))
	must(ecd.Encode(ptB, plainB))

	run("BGV Encode (16384 slots)", iters, func() {
		pt := bgv.NewPlaintext(params, params.MaxLevel())
		must(ecd.Encode(ptA, pt))
	})

	run("BGV Encrypt", iters, func() {
		_, err := enc.EncryptNew(plainA)
		must(err)
	})

	ctA, _ := enc.EncryptNew(plainA)
	ctB, _ := enc.EncryptNew(plainB)

	run("BGV HAdd (Enc(A) + Enc(B))", iters, func() {
		_, err := eval.AddNew(ctA, ctB)
		must(err)
	})

	run("BGV HMul + Relin (Enc(A) × Enc(B))", iters, func() {
		_, err := eval.MulRelinNew(ctA, ctB)
		must(err)
	})

	ctSum, _ := eval.AddNew(ctA, ctB)
	tmp := bgv.NewPlaintext(params, params.MaxLevel())
	run("BGV Decrypt + Decode", iters, func() {
		dec.Decrypt(ctSum, tmp)
		res := make([]uint64, N)
		must(ecd.Decode(tmp, res))
	})
}

func benchCKKS(iters int) {
	banner("Bench 2 · CKKS – Encrypt + Dot Product (Mul + InnerSum)")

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

	run("CKKS KeyGen (sk+pk+rlk+galois)", iters, func() {
		kgen2 := rlwe.NewKeyGenerator(params.Parameters)
		sk2, _ := kgen2.GenKeyPairNew()
		rlk2 := kgen2.GenRelinearizationKeyNew(sk2)
		gk := kgen2.GenGaloisKeysNew(params.GaloisElementsForInnerSum(1, n), sk2)
		_ = rlwe.NewMemEvaluationKeySet(rlk2, gk...)
	})

	run("CKKS Encode (8192 slots)", iters, func() {
		vals := make([]complex128, params.MaxSlots())
		for i, x := range a { vals[i] = complex(x, 0) }
		pt := ckks.NewPlaintext(params, params.MaxLevel())
		must(ecd.Encode(vals, pt))
	})

	run("CKKS Encrypt", iters, func() {
		ct := encryptVec(a, params, enc, ecd)
		_ = ct
	})

	ctA := encryptVec(a, params, enc, ecd)
	ctB := encryptVec(b, params, enc, ecd)

	run("CKKS MulRelin", iters, func() {
		ct, err := eval.MulRelinNew(ctA, ctB)
		must(err)
		_ = ct
	})

	run("CKKS Rescale", iters, func() {
		ct, _ := eval.MulRelinNew(ctA, ctB)
		must(eval.Rescale(ct, ct))
	})

	run("CKKS InnerSum (n=8)", iters, func() {
		ct, _ := eval.MulRelinNew(ctA, ctB)
		must(eval.Rescale(ct, ct))
		must(eval.InnerSum(ct, 1, n, ct))
	})

	run("CKKS Full DotProduct (Mul+Rescale+InnerSum)", iters, func() {
		ct, err := eval.MulRelinNew(ctA, ctB)
		must(err)
		must(eval.Rescale(ct, ct))
		must(eval.InnerSum(ct, 1, n, ct))
	})

	ctProd, _ := eval.MulRelinNew(ctA, ctB)
	must(eval.Rescale(ctProd, ctProd))
	must(eval.InnerSum(ctProd, 1, n, ctProd))

	run("CKKS Decrypt + Decode", iters, func() {
		pt := ckks.NewPlaintext(params, ctProd.Level())
		dec.Decrypt(ctProd, pt)
		vals := make([]complex128, params.MaxSlots())
		must(ecd.Decode(pt, vals))
	})
}

func benchMultiparty(iters int) {
	banner("Bench 3 · BGV Multiparty – CKG + Encrypt + CKS + Decrypt")

	params := newBGVParams()
	kgen := rlwe.NewKeyGenerator(params.Parameters)
	skAlice := kgen.GenSecretKeyNew()
	skBob := kgen.GenSecretKeyNew()

	run("MHE CKG (2 parties, 1 round)", iters, func() {
		crs, _ := sampling.NewKeyedPRNG([]byte("bench-crs"))
		ckg := multiparty.NewPublicKeyGenProtocol(params.Parameters)
		crp := ckg.SampleCRP(crs)
		saA, saB := ckg.AllocateShare(), ckg.AllocateShare()
		ckg.GenShare(skAlice, crp, &saA)
		ckg.GenShare(skBob, crp, &saB)
		agg := ckg.AllocateShare()
		ckg.AggregateShares(saA, saB, &agg)
		pk := rlwe.NewPublicKey(params.Parameters)
		ckg.GenPublicKey(agg, crp, pk)
	})

	crs, _ := sampling.NewKeyedPRNG([]byte("bench-crs"))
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
	N := params.MaxSlots()
	vals := make([]uint64, N)
	for i := range vals { vals[i] = uint64(i % 100) }
	ptxt := bgv.NewPlaintext(params, params.MaxLevel())
	must(ecd.Encode(vals, ptxt))
	enc := bgv.NewEncryptor(params, jointPK)

	run("MHE Encrypt (under joint pk)", iters, func() {
		_, err := enc.EncryptNew(ptxt)
		must(err)
	})

	ct, _ := enc.EncryptNew(ptxt)
	skZero := rlwe.NewSecretKey(params.Parameters)
	cks, _ := multiparty.NewKeySwitchProtocol(params.Parameters,
		ring.DiscreteGaussian{Sigma: 3.2, Bound: 19})

	run("MHE CKS (2 parties, 1 round)", iters, func() {
		csA := cks.AllocateShare(ct.Level())
		csB := cks.AllocateShare(ct.Level())
		cks.GenShare(skAlice, skZero, ct, &csA)
		cks.GenShare(skBob, skZero, ct, &csB)
		aggCKS := cks.AllocateShare(ct.Level())
		cks.AggregateShares(csA, csB, &aggCKS)
		ctOut := bgv.NewCiphertext(params, 1, ct.Level())
		cks.KeySwitch(ct, aggCKS, ctOut)
	})
}

func benchSearch(iters int) {
	banner("Bench 4 · Private Search – (record − query)² over 10 records")

	params, _ := bgv.NewParametersFromLiteral(bgv.ParametersLiteral{
		LogN: 13, LogQ: []int{54, 54, 54}, LogP: []int{55}, PlaintextModulus: 65537,
	})
	kgen := rlwe.NewKeyGenerator(params.Parameters)
	sk, pk := kgen.GenKeyPairNew()
	rlk := kgen.GenRelinearizationKeyNew(sk)
	enc := bgv.NewEncryptor(params, pk)
	dec := bgv.NewDecryptor(params, sk)
	eval := bgv.NewEvaluator(params, rlwe.NewMemEvaluationKeySet(rlk))
	ecd := bgv.NewEncoder(params)
	N := params.MaxSlots()

	words := []string{"apple","banana","cherry","date","elderberry","fig","grape","honeydew","kiwi","lemon"}
	fileVals := make([]uint64, N)
	for i, w := range words { fileVals[i] = wordToUint64(w) }
	ptFile := bgv.NewPlaintext(params, params.MaxLevel())
	must(ecd.Encode(fileVals, ptFile))
	ctFile, _ := enc.EncryptNew(ptFile)

	queryFP := wordToUint64("grape")
	queryVals := make([]uint64, N)
	for i := range queryVals { queryVals[i] = queryFP }
	ptQuery := bgv.NewPlaintext(params, params.MaxLevel())
	must(ecd.Encode(queryVals, ptQuery))
	ctQuery, _ := enc.EncryptNew(ptQuery)

	run("Search: Sub + MulRelin (match detection)", iters, func() {
		ctDiff, err := eval.SubNew(ctFile, ctQuery)
		must(err)
		_, err = eval.MulRelinNew(ctDiff, ctDiff)
		must(err)
	})

	ctDiff, _ := eval.SubNew(ctFile, ctQuery)
	ctMatch, _ := eval.MulRelinNew(ctDiff, ctDiff)
	tmp := bgv.NewPlaintext(params, params.MaxLevel())
	run("Search: Decrypt result", iters, func() {
		dec.Decrypt(ctMatch, tmp)
		res := make([]uint64, N)
		must(ecd.Decode(tmp, res))
	})
}

func benchCounting(iters int) {
	banner("Bench 5 · Encrypted Counting – 7 ballot additions")

	params := newBGVParams()
	kgen := rlwe.NewKeyGenerator(params.Parameters)
	sk, pk := kgen.GenKeyPairNew()
	rlk := kgen.GenRelinearizationKeyNew(sk)
	enc := bgv.NewEncryptor(params, pk)
	dec := bgv.NewDecryptor(params, sk)
	eval := bgv.NewEvaluator(params, rlwe.NewMemEvaluationKeySet(rlk))
	ecd := bgv.NewEncoder(params)
	N := params.MaxSlots()

	votes := []uint64{1, 1, 0, 1, 0, 1, 1}
	cts := make([]*rlwe.Ciphertext, len(votes))
	for i, v := range votes {
		vals := make([]uint64, N); vals[0] = v
		pt := bgv.NewPlaintext(params, params.MaxLevel())
		must(ecd.Encode(vals, pt))
		cts[i], _ = enc.EncryptNew(pt)
	}

	run("Counting: 7× Add (full tally)", iters, func() {
		tally := cts[0]
		for _, ct := range cts[1:] {
			must(eval.Add(tally, ct, tally))
		}
	})

	tally := cts[0]
	for _, ct := range cts[1:] { must(eval.Add(tally, ct, tally)) }
	tmp := bgv.NewPlaintext(params, tally.Level())
	run("Counting: Decrypt tally", iters, func() {
		dec.Decrypt(tally, tmp)
		res := make([]uint64, N)
		must(ecd.Decode(tmp, res))
	})
}

func benchAverage(iters int) {
	banner("Bench 6 · Encrypted Average – 6 additions + 1 scalar mul")

	params := newCKKSParams()
	kgen := rlwe.NewKeyGenerator(params.Parameters)
	sk, pk := kgen.GenKeyPairNew()
	rlk := kgen.GenRelinearizationKeyNew(sk)
	enc := ckks.NewEncryptor(params, pk)
	dec := ckks.NewDecryptor(params, sk)
	eval := ckks.NewEvaluator(params, rlwe.NewMemEvaluationKeySet(rlk))
	ecd := ckks.NewEncoder(params)

	readings := []float64{23.1, 19.8, 25.4, 22.7, 20.5, 24.3}
	cts := make([]*rlwe.Ciphertext, len(readings))
	for i, r := range readings {
		cts[i] = encryptFloat(r, params, enc, ecd)
	}

	run("Average: 6× Add + mulScalar(1/n) + Rescale", iters, func() {
		sum := cts[0]
		for _, ct := range cts[1:] { must(eval.Add(sum, ct, sum)) }
		_ = mulScalar(sum, 1.0/float64(len(readings)), params, ecd, eval)
	})

	sum := cts[0]
	for _, ct := range cts[1:] { must(eval.Add(sum, ct, sum)) }
	ctAvg := mulScalar(sum, 1.0/float64(len(readings)), params, ecd, eval)
	run("Average: Decrypt", iters, func() {
		_ = decryptFloat(ctAvg, params, dec, ecd)
	})
}

func benchML(iters int) {
	banner("Bench 7 · ML Inference – DotProduct + Poly ReLU (2 muls)")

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

	weights  := []float64{0.5, -1.2, 0.8, 0.3}
	features := []float64{1.0, 2.0, -0.5, 3.0}
	ctW := encryptVec(weights, params, enc, ecd)
	ctX := encryptVec(features, params, enc, ecd)

	run("ML: DotProduct (MulRelin+Rescale+InnerSum)", iters, func() {
		ct, err := eval.MulRelinNew(ctW, ctX)
		must(err)
		must(eval.Rescale(ct, ct))
		must(eval.InnerSum(ct, 1, n, ct))
	})

	ctZ, _ := eval.MulRelinNew(ctW, ctX)
	must(eval.Rescale(ctZ, ctZ))
	must(eval.InnerSum(ctZ, 1, n, ctZ))

	run("ML: Poly ReLU (0.5z + 0.125z²)", iters, func() {
		ctZ2, err := eval.MulRelinNew(ctZ, ctZ)
		must(err)
		must(eval.Rescale(ctZ2, ctZ2))
		t1 := mulScalar(ctZ, 0.5, params, ecd, eval)
		t2 := mulScalar(ctZ2, 0.125, params, ecd, eval)
		for t1.Level() > t2.Level() { eval.DropLevel(t1, 1) }
		for t2.Level() > t1.Level() { eval.DropLevel(t2, 1) }
		_, err = eval.AddNew(t1, t2)
		must(err)
	})

	run("ML: Full Inference (DotProduct + ReLU)", iters, func() {
		ct, err := eval.MulRelinNew(ctW, ctX)
		must(err)
		must(eval.Rescale(ct, ct))
		must(eval.InnerSum(ct, 1, n, ct))
		ct2, err := eval.MulRelinNew(ct, ct)
		must(err)
		must(eval.Rescale(ct2, ct2))
		t1 := mulScalar(ct, 0.5, params, ecd, eval)
		t2 := mulScalar(ct2, 0.125, params, ecd, eval)
		for t1.Level() > t2.Level() { eval.DropLevel(t1, 1) }
		for t2.Level() > t1.Level() { eval.DropLevel(t2, 1) }
		_, err = eval.AddNew(t1, t2)
		must(err)
	})

	_ = dec
}

func benchComparison(iters int) {
	banner("Bench 8 · Comparison – Degree-5 Sign Polynomial")

	params := newCKKSParams()
	kgen := rlwe.NewKeyGenerator(params.Parameters)
	sk, pk := kgen.GenKeyPairNew()
	rlk := kgen.GenRelinearizationKeyNew(sk)
	enc := ckks.NewEncryptor(params, pk)
	dec := ckks.NewDecryptor(params, sk)
	eval := ckks.NewEvaluator(params, rlwe.NewMemEvaluationKeySet(rlk))
	ecd := ckks.NewEncoder(params)

	ct := encryptFloat(0.4, params, enc, ecd)
	_ = dec

	run("Comparison: sign(x) degree-5 poly (3 MulRelin)", iters, func() {
		ctX2, err := eval.MulRelinNew(ct, ct)
		must(err)
		must(eval.Rescale(ctX2, ctX2))
		ctX3, err := eval.MulRelinNew(ct, ctX2)
		must(err)
		must(eval.Rescale(ctX3, ctX3))
		ctX5, err := eval.MulRelinNew(ctX2, ctX3)
		must(err)
		must(eval.Rescale(ctX5, ctX5))
		t1 := mulScalar(ct, 15.0/8.0, params, ecd, eval)
		t3 := mulScalar(ctX3, -35.0/16.0, params, ecd, eval)
		t5 := mulScalar(ctX5, 63.0/128.0, params, ecd, eval)
		minL := t1.Level()
		if t3.Level() < minL { minL = t3.Level() }
		if t5.Level() < minL { minL = t5.Level() }
		for t1.Level() > minL { eval.DropLevel(t1, 1) }
		for t3.Level() > minL { eval.DropLevel(t3, 1) }
		for t5.Level() > minL { eval.DropLevel(t5, 1) }
		ctSign, err := eval.AddNew(t1, t3)
		must(err)
		must(eval.Add(ctSign, t5, ctSign))
		ones := make([]complex128, params.MaxSlots())
		for i := range ones { ones[i] = 1 }
		ptOne := ckks.NewPlaintext(params, ctSign.Level())
		ptOne.Scale = ctSign.Scale
		must(ecd.Encode(ones, ptOne))
		must(eval.Add(ctSign, ptOne, ctSign))
		_ = mulScalar(ctSign, 0.5, params, ecd, eval)
	})
}

func benchDBQuery(iters int) {
	banner("Bench 9 · DB Query – AND (×) and OR (+−×) on encrypted columns")

	params, _ := bgv.NewParametersFromLiteral(bgv.ParametersLiteral{
		LogN: 13, LogQ: []int{54, 54, 54}, LogP: []int{55}, PlaintextModulus: 65537,
	})
	kgen := rlwe.NewKeyGenerator(params.Parameters)
	sk, pk := kgen.GenKeyPairNew()
	rlk := kgen.GenRelinearizationKeyNew(sk)
	enc := bgv.NewEncryptor(params, pk)
	dec := bgv.NewDecryptor(params, sk)
	eval := bgv.NewEvaluator(params, rlwe.NewMemEvaluationKeySet(rlk))
	ecd := bgv.NewEncoder(params)
	N := params.MaxSlots()

	active  := []uint64{1, 1, 0, 1, 0, 1, 0, 1}
	premium := []uint64{1, 0, 1, 1, 0, 1, 1, 0}
	makeCol := func(col []uint64) *rlwe.Ciphertext {
		vals := make([]uint64, N)
		copy(vals, col)
		pt := bgv.NewPlaintext(params, params.MaxLevel())
		must(ecd.Encode(vals, pt))
		ct, _ := enc.EncryptNew(pt)
		return ct
	}
	ctA := makeCol(active)
	ctP := makeCol(premium)

	run("DB AND (MulRelin)", iters, func() {
		_, err := eval.MulRelinNew(ctA, ctP)
		must(err)
	})

	run("DB OR (Add + Sub + MulRelin)", iters, func() {
		ctOR, err := eval.AddNew(ctA, ctP)
		must(err)
		ctAND, err := eval.MulRelinNew(ctA, ctP)
		must(err)
		must(eval.Sub(ctOR, ctAND, ctOR))
	})

	ctAND, _ := eval.MulRelinNew(ctA, ctP)
	tmp := bgv.NewPlaintext(params, ctAND.Level())
	run("DB Decrypt result column", iters, func() {
		dec.Decrypt(ctAND, tmp)
		res := make([]uint64, N)
		must(ecd.Decode(tmp, res))
	})
}

func benchThreshold(iters int) {
	banner("Bench 10 · Threshold Check – (value − threshold)²")

	params := newCKKSParams()
	kgen := rlwe.NewKeyGenerator(params.Parameters)
	sk, pk := kgen.GenKeyPairNew()
	rlk := kgen.GenRelinearizationKeyNew(sk)
	enc := ckks.NewEncryptor(params, pk)
	dec := ckks.NewDecryptor(params, sk)
	eval := ckks.NewEvaluator(params, rlwe.NewMemEvaluationKeySet(rlk))
	ecd := ckks.NewEncoder(params)

	diff := (55.0 - 50.0) / 100.0
	ctDiff := encryptFloat(diff, params, enc, ecd)
	_ = dec

	run("Threshold: (v−T)² (MulRelin + Rescale + mulScalar)", iters, func() {
		ctSq, err := eval.MulRelinNew(ctDiff, ctDiff)
		must(err)
		must(eval.Rescale(ctSq, ctSq))
		_ = mulScalar(ctSq, 100.0*100.0, params, ecd, eval)
	})
}

// ─────────────────────────────────────────────────────────────────────────────
// Summary table
// ─────────────────────────────────────────────────────────────────────────────

func printSummary() {
	fmt.Println()
	fmt.Println("╔═══════════════════════════════════════════════════════════════════════════════════════════╗")
	fmt.Println("║  SUMMARY TABLE                                                                            ║")
	fmt.Println("╠═══════════════════════════════════════════════════════════════════════════════════════════╣")
	fmt.Printf("║  %-42s  %8s  %8s  %8s  %8s  %8s ║\n", "Operation", "p50", "p95", "p99", "mean", "max")
	fmt.Println("╠═══════════════════════════════════════════════════════════════════════════════════════════╣")
	for _, s := range allStats {
		fmt.Printf("║  %-42s  %8s  %8s  %8s  %8s  %8s ║\n",
			truncate(s.Name, 42),
			s.P50.Round(time.Microsecond),
			s.P95.Round(time.Microsecond),
			s.P99.Round(time.Microsecond),
			s.Mean.Round(time.Microsecond),
			s.Max.Round(time.Microsecond),
		)
	}
	fmt.Println("╚═══════════════════════════════════════════════════════════════════════════════════════════╝")
}

func truncate(s string, n int) string {
	if len(s) <= n {
		return s
	}
	return s[:n-1] + "…"
}

// ─────────────────────────────────────────────────────────────────────────────
// main
// ─────────────────────────────────────────────────────────────────────────────

func main() {
	iters := 20
	if v := os.Getenv("BENCH_ITERS"); v != "" {
		if n, err := strconv.Atoi(v); err == nil && n > 0 {
			iters = n
		}
	}

	fmt.Println("┌────────────────────────────────────────────────────────────┐")
	fmt.Println("│  Lattigo v6 – HE Timing Benchmarks                         │")
	fmt.Println("│  Measures: min · mean · p50 · p95 · p99 · max · stddev     │")
	fmt.Println("└────────────────────────────────────────────────────────────┘")
	fmt.Printf("\n  Iterations per operation: %d  (set BENCH_ITERS=N to change)\n", iters)
	fmt.Println("  Keys are generated once per demo; only HE ops are timed.\n")

	benchBGV(iters)
	benchCKKS(iters)
	benchMultiparty(iters)
	benchSearch(iters)
	benchCounting(iters)
	benchAverage(iters)
	benchML(iters)
	benchComparison(iters)
	benchDBQuery(iters)
	benchThreshold(iters)

	printSummary()
}
