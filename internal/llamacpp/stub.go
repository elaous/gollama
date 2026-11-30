//go:build !llamacpp

package llamacpp

import (
	"context"
	"errors"

	"github.com/elaous/gollama/internal/llm"
)

const Available = false

var ErrContextFull = errors.New("llamacpp: prompt exceeds context window")

var errNotBuilt = errors.New("llamacpp: built without the llamacpp tag")

type Options struct {
	ModelPath  string
	ContextLen int
	Threads    int
	Embeddings bool
}

type Engine struct{}

func Open(Options) (*Engine, error) { return nil, errNotBuilt }

func (*Engine) Close() {}

func (*Engine) Chat(context.Context, []llm.Message, []llm.ToolSpec, llm.Options) (llm.Response, error) {
	return llm.Response{}, errNotBuilt
}

func (*Engine) ChatStream(context.Context, []llm.Message, []llm.ToolSpec, llm.Options, func(string)) (llm.Response, error) {
	return llm.Response{}, errNotBuilt
}

func (*Engine) Embed(context.Context, []string) ([][]float32, error) { return nil, errNotBuilt }
