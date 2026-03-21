package main

import (
	"fmt"
	"math"
	"os"

	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
)

// ─────────────────────────────────────────────────────────────────────────────
// Parameters
// ─────────────────────────────────────────────────────────────────────────────

// newParams returns a CKKS parameter set with 4 multiplicative levels.
// LogQ entries: first is the "special" modulus, the rest are level moduli.
// LogDefaultScale=40 means each plaintext is scaled by 2^40.
func newParams() ckks.Parameters {
	p, err := ckks.NewParametersFromLiteral(ckks.ParametersLiteral{
		LogN:            10,   // 2^10 = 1024 polynomial degree; 512 slots
		LogQ:            []int{55, 40, 40, 40, 40}, // 5 primes → 4 usable levels
		LogP:            []int{60},                  // key-switching prime
		LogDefaultScale: 40,                          // 2^40 precision scaling
	})
	must(err)
	return p
}

// ─────────────────────────────────────────────────────────────────────────────
// Main
// ─────────────────────────────────────────────────────────────────────────────

func main() {
	message := "Hello CKKS"
	if len(os.Args) > 1 {
		message = os.Args[1]
	}

	fmt.Println("══════════════════════════════════════════════════════")
	fmt.Println("  HEAAN (CKKS) Homomorphic Encryption — Demo")
	fmt.Println("  Lattigo v6  ·  github.com/tuneinsight/lattigo")
	fmt.Println("══════════════════════════════════════════════════════")

	// ── Phase 1: Setup ────────────────────────────────────────────────────────

	fmt.Println("\n▶  Phase 1 — System Setup")

	params := newParams()

	kgen := rlwe.NewKeyGenerator(params.Parameters)
	sk, pk := kgen.GenKeyPairNew()

	// Relinearization key: collapses a degree-2 ciphertext (post-multiply) back to degree 1
	rlk := kgen.GenRelinearizationKeyNew(sk)
	evkSet := rlwe.NewMemEvaluationKeySet(rlk)

	enc := ckks.NewEncryptor(params, pk)
	dec := ckks.NewDecryptor(params, sk)
	eval := ckks.NewEvaluator(params, evkSet)
	ecd := ckks.NewEncoder(params)

	slots := params.MaxSlots()
	fmt.Printf("   LogN=%d  slots=%d  levels=%d  scale=2^%d\n",
		params.LogN(), slots, params.MaxLevel(), params.LogDefaultScale())

	// ── Phase 2: Encryption ───────────────────────────────────────────────────

	fmt.Printf("\n▶  Phase 2 — Encryption\n")
	fmt.Printf("   Input message: %q\n", message)

	// Encode: each character's ASCII value → complex slot, remaining slots = 0
	values := make([]complex128, slots)
	for i, ch := range message {
		values[i] = complex(float64(ch), 0)
	}
	printSlots("   Encoded slots (first 5)", values, 5)

	// Encode complex slice → plaintext polynomial (scaled internally by 2^LogDefaultScale)
	pt := ckks.NewPlaintext(params, params.MaxLevel())
	must(ecd.Encode(values, pt))

	// Encrypt plaintext polynomial → ciphertext pair (c0, c1)
	ct, err := enc.EncryptNew(pt)
	must(err)

	fmt.Printf("   Ciphertext level: %d / %d\n", ct.Level(), params.MaxLevel())
	fmt.Printf("   Ciphertext scale: 2^%.0f\n", math.Log2(ct.Scale.Float64()))

	// ── Phase 3: Homomorphic Operations ──────────────────────────────────────

	fmt.Println("\n▶  Phase 3 — Homomorphic Operations (on encrypted data)")

	// Addition: ct + ct → every slot value doubles
	ctAdd, err := eval.AddNew(ct, ct)
	must(err)
	fmt.Println("   [+] Addition complete — values doubled while encrypted")

	// Multiplication: ct × ct → every slot value squared
	// MulRelinNew = Mul + Relinearize in one call (uses the rlk we generated)
	ctMul, err := eval.MulRelinNew(ct, ct)
	must(err)

	// Rescale: divides by 2^LogDefaultScale to restore precision, consumes one level
	must(eval.Rescale(ctMul, ctMul))

	fmt.Printf("   [×] MulRelin + Rescale complete — level now %d\n", ctMul.Level())

	// ── Phase 4: Decryption ───────────────────────────────────────────────────

	fmt.Println("\n▶  Phase 4 — Decryption")

	// Verify the addition result: should be 2× each ASCII value
	ptAdd := ckks.NewPlaintext(params, ctAdd.Level())
	dec.Decrypt(ctAdd, ptAdd)
	addVals := make([]complex128, slots)
	must(ecd.Decode(ptAdd, addVals))
	fmt.Println("   Addition check (first 3 slots, expect 2× ASCII):")
	for i := 0; i < 3 && i < len(message); i++ {
		fmt.Printf("     slot[%d]: expected %.0f  got %.2f\n",
			i, 2*float64(message[i]), real(addVals[i]))
	}

	// Decrypt the original ciphertext to verify full round-trip
	ptOut := ckks.NewPlaintext(params, ct.Level())
	dec.Decrypt(ct, ptOut)
	decoded := make([]complex128, slots)
	must(ecd.Decode(ptOut, decoded))

	// Round real part of each slot to the nearest integer, convert back to byte
	result := make([]byte, len(message))
	for i := 0; i < len(message); i++ {
		result[i] = byte(math.Round(real(decoded[i])))
	}

	fmt.Printf("\n   Original:  %q\n", message)
	fmt.Printf("   Decrypted: %q\n", string(result))

	if string(result) == message {
		fmt.Println("\n✓  Success — decrypted message matches original")
	} else {
		fmt.Println("\n⚠  Mismatch — check parameters or rounding")
		for i := 0; i < len(message); i++ {
			fmt.Printf("     slot[%d]: encoded=%.0f  decoded=%.4f  rounded=%d\n",
				i, real(values[i]), real(decoded[i]), result[i])
		}
	}

	fmt.Printf("\n   Remaining levels after mul+rescale: %d\n", ctMul.Level())
	fmt.Printf("   (Each MulRelin+Rescale consumes 1 level; started with %d)\n\n",
		params.MaxLevel())
}

// ─────────────────────────────────────────────────────────────────────────────
// Helpers
// ─────────────────────────────────────────────────────────────────────────────

// must panics if err is non-nil.
func must(err error) {
	if err != nil {
		panic(err)
	}
}

// printSlots prints the real part of the first n complex slots.
func printSlots(label string, values []complex128, n int) {
	fmt.Printf("%s: [", label)
	for i := 0; i < n && i < len(values); i++ {
		if i > 0 {
			fmt.Print(", ")
		}
		fmt.Printf("%.0f", real(values[i]))
	}
	if len(values) > n {
		fmt.Print(", ...")
	}
	fmt.Println("]")
}

/*
% go mod tidy
go run main.go "your message here"
go: finding module for package github.com/kr/text
go: found github.com/kr/text in github.com/kr/text v0.2.0
══════════════════════════════════════════════════════
  HEAAN (CKKS) Homomorphic Encryption — Demo
  Lattigo v6  ·  github.com/tuneinsight/lattigo
══════════════════════════════════════════════════════

▶  Phase 1 — System Setup
   LogN=10  slots=512  levels=4  scale=2^40

▶  Phase 2 — Encryption
   Input message: "your message here"
   Encoded slots (first 5): [121, 111, 117, 114, 32, ...]
   Ciphertext level: 4 / 4
   Ciphertext scale: 2^40

▶  Phase 3 — Homomorphic Operations (on encrypted data)
   [+] Addition complete — values doubled while encrypted
   [×] MulRelin + Rescale complete — level now 3

▶  Phase 4 — Decryption
   Addition check (first 3 slots, expect 2× ASCII):
     slot[0]: expected 242  got 242.00
     slot[1]: expected 222  got 222.00
     slot[2]: expected 234  got 234.00

   Original:  "your message here"
   Decrypted: "your message here"

✓  Success — decrypted message matches original

   Remaining levels after mul+rescale: 3
   (Each MulRelin+Rescale consumes 1 level; started with 4)
*/