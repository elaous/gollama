package llm

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"
)

func TestFakeScriptedToolThenAnswer(t *testing.T) {
	f := NewFake(
		Response{ToolCalls: []ToolCall{{ID: "1", Name: "clock", Args: json.RawMessage(`{}`)}}},
		Response{Text: "It's 14:32."},
	)
	ctx := context.Background()

	r1, err := f.Chat(ctx, []Message{{Role: RoleUser, Text: "what time is now?"}}, nil, Options{})
	if err != nil || r1.Stop != StopToolUse {
		t.Fatalf("first: %+v %v", r1, err)
	}
	r2, err := f.Chat(ctx, nil, nil, Options{})
	if err != nil || r2.Stop != StopEnd || r2.Text != "It's 14:32." {
		t.Fatalf("second: %+v %v", r2, err)
	}
	if _, err := f.Chat(ctx, nil, nil, Options{}); err != ErrScriptExhausted {
		t.Fatalf("want exhausted, got %v", err)
	}
}

func TestOllamaStreamAccumulates(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var req ollamaRequest
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil || !req.Stream {
			t.Errorf("want stream request, got %+v %v", req, err)
		}
		for _, line := range []string{
			`{"message":{"role":"assistant","content":"Hel"}}`,
			`{"message":{"role":"assistant","content":"lo"}}`,
			`{"message":{"role":"assistant","content":""},"done":true,"prompt_eval_count":7,"eval_count":2}`,
		} {
			w.Write([]byte(line + "\n"))
			w.(http.Flusher).Flush()
		}
	}))
	defer srv.Close()

	var tokens []string
	r, err := NewOllama(srv.URL, "m").ChatStream(context.Background(), nil, nil, Options{}, func(s string) { tokens = append(tokens, s) })
	if err != nil {
		t.Fatal(err)
	}
	if r.Text != "Hello" || len(tokens) != 2 || tokens[0] != "Hel" {
		t.Fatalf("text=%q tokens=%v", r.Text, tokens)
	}
	if r.Usage.InputTokens != 7 || r.Usage.OutputTokens != 2 || r.Stop != StopEnd {
		t.Fatalf("resp = %+v", r)
	}
}

func TestOllamaStreamToolCallAndError(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Write([]byte(`{"message":{"tool_calls":[{"function":{"name":"clock","arguments":{}}}]}}` + "\n"))
	}))
	defer srv.Close()
	r, err := NewOllama(srv.URL, "m").ChatStream(context.Background(), nil, nil, Options{}, nil)
	if err != nil || r.Stop != StopToolUse || len(r.ToolCalls) != 1 {
		t.Fatalf("resp=%+v err=%v", r, err)
	}

	bad := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Write([]byte(`{"error":"model not found"}` + "\n"))
	}))
	defer bad.Close()
	if _, err := NewOllama(bad.URL, "m").ChatStream(context.Background(), nil, nil, Options{}, nil); err == nil {
		t.Fatal("want stream error")
	}
}

func TestFakeStreamsWords(t *testing.T) {
	f := NewFake(Response{Text: "one two three"})
	var got []string
	r, err := f.ChatStream(context.Background(), nil, nil, Options{}, func(s string) { got = append(got, s) })
	if err != nil || r.Text != "one two three" || len(got) != 3 || got[0] != "one " {
		t.Fatalf("got=%v resp=%+v err=%v", got, r, err)
	}
}

func TestOllamaToolCallRoundTrip(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var req ollamaRequest
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			t.Error(err)
		}
		if req.Model != "m" || len(req.Tools) != 1 || req.Options["temperature"] != 0.0 {
			t.Errorf("bad request: %+v", req)
		}
		w.Write([]byte(`{"message":{"role":"assistant","content":"","tool_calls":[{"function":{"name":"clock","arguments":{}}}]},"prompt_eval_count":12,"eval_count":5}`))
	}))
	defer srv.Close()

	c := NewOllama(srv.URL, "m")
	spec := ToolSpec{Name: "clock", Description: "current time", Schema: json.RawMessage(`{"type":"object","properties":{}}`)}
	r, err := c.Chat(context.Background(), []Message{{Role: RoleUser, Text: "time?"}}, []ToolSpec{spec}, Options{})
	if err != nil {
		t.Fatal(err)
	}
	if r.Stop != StopToolUse || len(r.ToolCalls) != 1 || r.ToolCalls[0].Name != "clock" {
		t.Fatalf("bad response: %+v", r)
	}
	if r.Usage.InputTokens != 12 || r.Usage.OutputTokens != 5 {
		t.Fatalf("bad usage: %+v", r.Usage)
	}
}
