package llm

import (
	"context"
	"errors"
	"strings"
	"sync"
)

var ErrScriptExhausted = errors.New("fake client: script exhausted")

type Fake struct {
	mu     sync.Mutex
	script []Response
	Calls  [][]Message
}

func NewFake(script ...Response) *Fake {
	return &Fake{script: script}
}

func (f *Fake) ChatStream(ctx context.Context, msgs []Message, tools []ToolSpec, opts Options, onToken func(string)) (Response, error) {
	resp, err := f.Chat(ctx, msgs, tools, opts)
	if err != nil || onToken == nil {
		return resp, err
	}
	words := strings.SplitAfter(resp.Text, " ")
	for _, w := range words {
		if w != "" {
			onToken(w)
		}
	}
	return resp, nil
}

func (f *Fake) Chat(_ context.Context, msgs []Message, _ []ToolSpec, _ Options) (Response, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.Calls = append(f.Calls, append([]Message(nil), msgs...))
	if len(f.script) == 0 {
		return Response{}, ErrScriptExhausted
	}
	r := f.script[0]
	f.script = f.script[1:]
	if r.Stop == "" {
		r.Stop = StopEnd
		if len(r.ToolCalls) > 0 {
			r.Stop = StopToolUse
		}
	}
	return r, nil
}
