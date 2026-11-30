package vector

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"testing"
)

func fill(t *testing.T, s *Store, texts ...string) {
	t.Helper()
	vecs, err := HashEmbedder{}.Embed(context.Background(), texts)
	if err != nil {
		t.Fatal(err)
	}
	for i, text := range texts {
		if err := s.Add(text, vecs[i]); err != nil {
			t.Fatal(err)
		}
	}
}

func TestSearchRanksBySharedMeaning(t *testing.T) {
	s := NewStore()
	fill(t, s, "my dog is named Max", "invoice is due on friday", "I live in Brazil")

	q, _ := HashEmbedder{}.Embed(context.Background(), []string{"what is the dog called"})
	hits, err := s.Search(q[0], 2)
	if err != nil {
		t.Fatal(err)
	}
	if len(hits) != 2 || hits[0].Text != "my dog is named Max" {
		t.Fatalf("hits = %+v", hits)
	}
	if hits[0].Score <= hits[1].Score {
		t.Fatalf("not sorted: %+v", hits)
	}
}

func TestIdenticalTextScoresOne(t *testing.T) {
	s := NewStore()
	fill(t, s, "hello brave new world")
	q, _ := HashEmbedder{}.Embed(context.Background(), []string{"hello brave new world"})
	hits, _ := s.Search(q[0], 1)
	if hits[0].Score < 0.999 {
		t.Fatalf("score = %v", hits[0].Score)
	}
}

func TestDimensionMismatch(t *testing.T) {
	s := NewStore()
	if err := s.Add("a", []float32{1, 0}); err != nil {
		t.Fatal(err)
	}
	if err := s.Add("b", []float32{1, 0, 0}); err == nil {
		t.Fatal("want dimension error")
	}
	if _, err := s.Search([]float32{1, 0, 0}, 1); err == nil {
		t.Fatal("want dimension error on search")
	}
}

func TestSaveLoadRoundTrip(t *testing.T) {
	path := filepath.Join(t.TempDir(), "store.json")
	s := NewStore()
	fill(t, s, "my dog is named Max", "invoice is due on friday")
	if err := s.Save(path); err != nil {
		t.Fatal(err)
	}

	loaded := NewStore()
	if err := loaded.Load(path); err != nil {
		t.Fatal(err)
	}
	if loaded.Len() != 2 {
		t.Fatalf("len = %d", loaded.Len())
	}
	if err := NewStore().Load(filepath.Join(t.TempDir(), "absent.json")); err != nil {
		t.Fatalf("missing file should be fine: %v", err)
	}
}

func TestOllamaEmbedder(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var req struct {
			Model string   `json:"model"`
			Input []string `json:"input"`
		}
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil || req.Model != "m" || len(req.Input) != 2 {
			t.Errorf("bad request: %+v %v", req, err)
		}
		w.Write([]byte(`{"embeddings":[[1,0],[0,1]]}`))
	}))
	defer srv.Close()

	vecs, err := NewOllamaEmbedder(srv.URL, "m").Embed(context.Background(), []string{"a", "b"})
	if err != nil || len(vecs) != 2 || vecs[1][1] != 1 {
		t.Fatalf("vecs = %v err = %v", vecs, err)
	}
}
