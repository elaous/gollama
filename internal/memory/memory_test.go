package memory

import (
	"context"
	"encoding/json"
	"path/filepath"
	"testing"

	"github.com/elaous/gollama/internal/vector"
)

func TestRememberPersistsAndRecallFilters(t *testing.T) {
	ctx := context.Background()
	path := filepath.Join(t.TempDir(), "mem.json")

	m, err := New(vector.HashEmbedder{}, path, 2, 0.1)
	if err != nil {
		t.Fatal(err)
	}
	for _, fact := range []string{"my dog is named Max", "invoice is due on friday"} {
		if err := m.Remember(ctx, fact); err != nil {
			t.Fatal(err)
		}
	}

	reopened, err := New(vector.HashEmbedder{}, path, 2, 0.1)
	if err != nil {
		t.Fatal(err)
	}
	got, err := reopened.Recall(ctx, "what is my dog called")
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 1 || got[0] != "my dog is named Max" {
		t.Fatalf("recall = %v", got)
	}
}

func TestRecallEmptyStore(t *testing.T) {
	m, _ := New(vector.HashEmbedder{}, "", 3, 0)
	got, err := m.Recall(context.Background(), "anything")
	if err != nil || got != nil {
		t.Fatalf("got %v, %v", got, err)
	}
}

func TestRememberTool(t *testing.T) {
	m, _ := New(vector.HashEmbedder{}, "", 3, 0)
	tool := Tool(m)

	out, err := tool.Run(context.Background(), json.RawMessage(`{"text":"I like tea"}`))
	if err != nil || out != "saved" || m.Store.Len() != 1 {
		t.Fatalf("out=%q err=%v len=%d", out, err, m.Store.Len())
	}
	if _, err := tool.Run(context.Background(), json.RawMessage(`{}`)); err == nil {
		t.Fatal("want error for empty text")
	}
}
