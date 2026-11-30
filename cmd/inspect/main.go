package main

import (
	"context"
	"fmt"
	"math"

	"github.com/elaous/gollama/internal/vector"
)

func main() {
	ctx := context.Background()
	emb := vector.HashEmbedder{}
	facts := []string{
		"my dog is named Max",
		"dog food is on sale",
		"invoice is due on friday",
		"I live in Brazil",
	}
	query := "what is the dog called"

	store := vector.NewStore()
	vecs, _ := emb.Embed(ctx, facts)
	for i, f := range facts {
		_ = store.Add(f, vecs[i])
	}

	fmt.Println("STORED ITEMS")
	for i, f := range facts {
		fmt.Printf("%q  dim=%d  nonzero=%v  norm=%.3f\n", f, len(vecs[i]), nonzero(vecs[i]), norm(vecs[i]))
	}

	q, _ := emb.Embed(ctx, []string{query})
	fmt.Printf("\nQUERY %q  nonzero=%v\n\nSCORES\n", query, nonzero(q[0]))
	hits, _ := store.Search(q[0], 0)
	for _, h := range hits {
		fmt.Printf("%.3f  angle=%.1f deg  %q\n", h.Score, math.Acos(float64(h.Score))*180/math.Pi, h.Text)
	}

	path := "/tmp/store.json"
	_ = store.Save(path)
	fmt.Println("\nsaved", path)
}

func nonzero(v []float32) []string {
	var out []string
	for i, x := range v {
		if x != 0 {
			out = append(out, fmt.Sprintf("[%d]=%.3f", i, x))
		}
	}
	return out
}

func norm(v []float32) float64 {
	var s float64
	for _, x := range v {
		s += float64(x) * float64(x)
	}
	return math.Sqrt(s)
}
