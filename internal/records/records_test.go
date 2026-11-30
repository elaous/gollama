package records

import (
	"context"
	"path/filepath"
	"strings"
	"testing"

	"github.com/elaous/gollama/internal/vector"
)

func newStore(t *testing.T, path string) *Store {
	t.Helper()
	s, err := New(vector.HashEmbedder{}, path, 2, 0.1)
	if err != nil {
		t.Fatal(err)
	}
	return s
}

func TestRecallCitesSource(t *testing.T) {
	ctx := context.Background()
	s := newStore(t, "")
	if err := s.Add(ctx, "lab1", "Hemograma", "2026-03-01", "Hemoglobina 11.2 g/dL, ferritina baixa"); err != nil {
		t.Fatal(err)
	}
	if err := s.Add(ctx, "rx1", "Receita", "2026-04-10", "Losartana 50 mg uma vez ao dia para hipertensao"); err != nil {
		t.Fatal(err)
	}
	got, err := s.Recall(ctx, "qual a dose de losartana")
	if err != nil {
		t.Fatal(err)
	}
	if len(got) == 0 || !strings.HasPrefix(got[0], "[Receita, 2026-04-10]") {
		t.Fatalf("got %v", got)
	}
}

func TestPersistAndRemove(t *testing.T) {
	ctx := context.Background()
	path := filepath.Join(t.TempDir(), "records.json")
	s := newStore(t, path)
	if err := s.Add(ctx, "a", "A", "2026-01-01", "diabetes tipo dois metformina"); err != nil {
		t.Fatal(err)
	}
	if err := s.Add(ctx, "b", "B", "2026-01-02", "alergia a dipirona"); err != nil {
		t.Fatal(err)
	}
	reloaded := newStore(t, path)
	if len(reloaded.IDs()) != 2 {
		t.Fatalf("ids %v", reloaded.IDs())
	}
	if err := reloaded.Remove("a"); err != nil {
		t.Fatal(err)
	}
	got, _ := reloaded.Recall(ctx, "metformina")
	if len(got) != 0 {
		t.Fatalf("removed record still recalled: %v", got)
	}
}

func TestChunkSplitsLongText(t *testing.T) {
	long := strings.Repeat("Frase de exemplo clinica. ", 100)
	chunks := Chunk(long)
	if len(chunks) < 2 {
		t.Fatalf("want multiple chunks, got %d", len(chunks))
	}
	for _, c := range chunks {
		if len([]rune(c)) > maxChunkChars+50 {
			t.Fatalf("chunk too long: %d", len([]rune(c)))
		}
	}
}
