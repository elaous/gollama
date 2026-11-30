package memory

import (
	"context"
	"strings"
	"testing"

	"github.com/elaous/gollama/internal/llm"
	"github.com/elaous/gollama/internal/vector"
)

func newMem(t *testing.T, dedupe float32) *Memory {
	t.Helper()
	m, err := New(vector.HashEmbedder{}, "", 3, 0.1)
	if err != nil {
		t.Fatal(err)
	}
	m.DedupeScore = dedupe
	return m
}

func TestLearnStoresExtractedFacts(t *testing.T) {
	mem := newMem(t, 0.9)
	fake := llm.NewFake(llm.Response{Text: "```json\n[\"User's dog is named Max\", \"  \"]\n```"})
	l := &Learner{LLM: fake, Mem: mem}

	if err := l.Learn(context.Background(), "my dog is named Max, can you help with a poem", "Sure!"); err != nil {
		t.Fatal(err)
	}
	if mem.Store.Len() != 1 {
		t.Fatalf("len = %d, want 1", mem.Store.Len())
	}
	prompt := fake.Calls[0]
	if prompt[0].Role != llm.RoleSystem || !strings.Contains(prompt[1].Text, "my dog is named Max") {
		t.Fatalf("bad prompt: %+v", prompt)
	}
}

func TestLearnEmptyAndInvalidReplies(t *testing.T) {
	mem := newMem(t, 0.9)
	ctx := context.Background()

	if err := (&Learner{LLM: llm.NewFake(llm.Response{Text: "[]"}), Mem: mem}).Learn(ctx, "hi", "hello"); err != nil || mem.Store.Len() != 0 {
		t.Fatalf("empty: err=%v len=%d", err, mem.Store.Len())
	}
	if err := (&Learner{LLM: llm.NewFake(llm.Response{Text: "I could not find any."}), Mem: mem}).Learn(ctx, "hi", "hello"); err == nil {
		t.Fatal("want error for non-JSON reply")
	}
}

func TestParseFactsCapsCount(t *testing.T) {
	facts, err := parseFacts(`["a","b","c","d","e","f","g"]`)
	if err != nil || len(facts) != maxFactsPerTurn {
		t.Fatalf("facts=%v err=%v", facts, err)
	}
}

func TestDedupeReplacesNearDuplicate(t *testing.T) {
	mem := newMem(t, 0.9)
	ctx := context.Background()

	for _, f := range []string{"my dog is named Max", "my dog is named Max!", "I live in Brazil"} {
		if err := mem.Remember(ctx, f); err != nil {
			t.Fatal(err)
		}
	}
	if mem.Store.Len() != 2 {
		t.Fatalf("len = %d, want 2", mem.Store.Len())
	}
	got, _ := mem.Recall(ctx, "dog name")
	if len(got) != 1 || got[0] != "my dog is named Max!" {
		t.Fatalf("recall = %v", got)
	}
}

func TestDedupeDisabledKeepsDuplicates(t *testing.T) {
	mem := newMem(t, 0)
	ctx := context.Background()
	_ = mem.Remember(ctx, "my dog is named Max")
	_ = mem.Remember(ctx, "my dog is named Max")
	if mem.Store.Len() != 2 {
		t.Fatalf("len = %d, want 2", mem.Store.Len())
	}
}
