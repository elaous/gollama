//go:build llamacpp

package llamacpp

import (
	"context"
	"os"
	"strings"
	"testing"

	"github.com/elaous/gollama/internal/llm"
)

func TestChatStreamsRealModel(t *testing.T) {
	path := os.Getenv("GOLLAMA_TEST_MODEL")
	if path == "" {
		t.Skip("GOLLAMA_TEST_MODEL not set")
	}
	e, err := Open(Options{ModelPath: path, ContextLen: 1024, Threads: 4})
	if err != nil {
		t.Fatal(err)
	}
	defer e.Close()

	var streamed strings.Builder
	resp, err := e.ChatStream(context.Background(), []llm.Message{
		{Role: llm.RoleSystem, Text: "Responda em português, em uma frase curta."},
		{Role: llm.RoleUser, Text: "O que é hipertensão?"},
	}, nil, llm.Options{MaxTokens: 60}, func(s string) { streamed.WriteString(s) })
	if err != nil {
		t.Fatal(err)
	}
	if resp.Text == "" || resp.Text != streamed.String() || resp.Usage.OutputTokens == 0 {
		t.Fatalf("resp %+v streamed %q", resp, streamed.String())
	}
	t.Log(resp.Text)
}

func TestCancelStopsGeneration(t *testing.T) {
	path := os.Getenv("GOLLAMA_TEST_MODEL")
	if path == "" {
		t.Skip("GOLLAMA_TEST_MODEL not set")
	}
	e, err := Open(Options{ModelPath: path, ContextLen: 1024})
	if err != nil {
		t.Fatal(err)
	}
	defer e.Close()
	ctx, cancel := context.WithCancel(context.Background())
	n := 0
	_, err = e.ChatStream(ctx, []llm.Message{{Role: llm.RoleUser, Text: "Conte de 1 até 100, separando por vírgulas."}}, nil,
		llm.Options{MaxTokens: 200}, func(string) {
			if n++; n == 3 {
				cancel()
			}
		})
	if err == nil {
		t.Fatal("want cancellation error")
	}
}

func TestMaxTokensReportsLength(t *testing.T) {
	path := os.Getenv("GOLLAMA_TEST_MODEL")
	if path == "" {
		t.Skip("GOLLAMA_TEST_MODEL not set")
	}
	e, err := Open(Options{ModelPath: path, ContextLen: 1024})
	if err != nil {
		t.Fatal(err)
	}
	defer e.Close()
	resp, err := e.Chat(context.Background(), []llm.Message{{Role: llm.RoleUser, Text: "Explique diabetes em detalhes."}}, nil, llm.Options{MaxTokens: 3})
	if err != nil {
		t.Fatal(err)
	}
	if resp.Stop != llm.StopLength {
		t.Fatalf("stop = %q", resp.Stop)
	}
}
