package records

import (
	"context"
	"os"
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

func TestEmbedderChangeReembeds(t *testing.T) {
	ctx := context.Background()
	path := filepath.Join(t.TempDir(), "records.json")
	small, err := New(vector.HashEmbedder{Dim: 64}, path, 2, 0.1)
	if err != nil {
		t.Fatal(err)
	}
	if err := small.Add(ctx, "a", "A", "2026-01-01", "metformina para diabetes"); err != nil {
		t.Fatal(err)
	}
	big, err := New(vector.HashEmbedder{Dim: 128}, path, 2, 0.1)
	if err != nil {
		t.Fatalf("open with new embedder: %v", err)
	}
	got, _ := big.Recall(ctx, "metformina")
	if len(got) != 1 {
		t.Fatalf("recall after re-embed: %v", got)
	}
}

func TestCorruptFileIsSetAside(t *testing.T) {
	path := filepath.Join(t.TempDir(), "records.json")
	if err := os.WriteFile(path, []byte(`{"trunc`), 0o600); err != nil {
		t.Fatal(err)
	}
	s := newStore(t, path)
	if len(s.IDs()) != 0 {
		t.Fatal("want empty store")
	}
	if matches, err := filepath.Glob(path + ".corrupt-*"); err != nil || len(matches) != 1 {
		t.Fatal("corrupt file not preserved")
	}
}

func TestFailedAddLeavesStoreUntouched(t *testing.T) {
	ctx := context.Background()
	s := newStore(t, "")
	if err := s.Add(ctx, "a", "A", "2026-01-01", "primeiro registro"); err != nil {
		t.Fatal(err)
	}
	s.Embedder = vector.HashEmbedder{Dim: 999}
	if err := s.Add(ctx, "b", "B", "2026-01-02", "segundo registro"); err == nil {
		t.Fatal("want dimension error")
	}
	if ids := s.IDs(); len(ids) != 1 || ids[0] != "a" {
		t.Fatalf("ids after failed add: %v", ids)
	}
}

func TestOverviewNewestFirst(t *testing.T) {
	ctx := context.Background()
	s := newStore(t, "")
	_ = s.Add(ctx, "a", "Antigo", "2025-01-01", "texto antigo")
	_ = s.Add(ctx, "b", "Novo", "2026-01-01", "texto novo")
	got := s.Overview(1)
	if len(got) != 1 || !strings.HasPrefix(got[0], "[Novo,") {
		t.Fatalf("got %v", got)
	}
}
