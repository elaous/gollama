//go:build llamacpp

package llamacpp

/*
#cgo CFLAGS: -I${SRCDIR}/include -Wno-deprecated-declarations
#cgo CXXFLAGS: -I${SRCDIR}/include
#cgo linux,!android,amd64 LDFLAGS: -L${SRCDIR}/lib/host
#cgo linux,!android,arm64 LDFLAGS: -L${SRCDIR}/lib/host
#cgo android,arm64 LDFLAGS: -L${SRCDIR}/lib/android-arm64
#cgo android,amd64 LDFLAGS: -L${SRCDIR}/lib/android-amd64
#cgo LDFLAGS: -lllama -lggml -lggml-cpu -lggml-base -lm
#cgo linux,!android LDFLAGS: -lstdc++
#cgo android LDFLAGS: -llog -lc++_static -lc++abi
#include <stdlib.h>
#include "shim.h"
void gl_backend_once(void);
*/
import "C"

import (
	"context"
	"errors"
	"fmt"
	"runtime/cgo"
	"sync"
	"unsafe"

	"github.com/elaous/gollama/internal/llm"
)

const Available = true

const errBufLen = 256

type Options struct {
	ModelPath  string
	ContextLen int
	Threads    int
	Embeddings bool
}

type Engine struct {
	mu sync.Mutex
	e  *C.gl_engine
}

func Open(o Options) (*Engine, error) {
	if o.ContextLen <= 0 {
		o.ContextLen = 4096
	}
	if o.Threads <= 0 {
		o.Threads = 4
	}
	backendOnce.Do(func() { C.gl_backend_once() })
	path := C.CString(o.ModelPath)
	defer C.free(unsafe.Pointer(path))
	errBuf := (*C.char)(C.calloc(errBufLen, 1))
	defer C.free(unsafe.Pointer(errBuf))
	emb := C.int(0)
	if o.Embeddings {
		emb = 1
	}
	e := C.gl_open(path, C.int(o.ContextLen), C.int(o.Threads), emb, errBuf, errBufLen)
	if e == nil {
		return nil, fmt.Errorf("llamacpp: %s: %s", o.ModelPath, C.GoString(errBuf))
	}
	return &Engine{e: e}, nil
}

func (g *Engine) Close() {
	g.mu.Lock()
	defer g.mu.Unlock()
	if g.e != nil {
		C.gl_close(g.e)
		g.e = nil
	}
}

type generation struct {
	ctx     context.Context
	onToken func(string)
	pending []byte
}

func (g *generation) push(piece []byte) bool {
	if g.ctx.Err() != nil {
		return false
	}
	g.pending = append(g.pending, piece...)
	cut := completeUTF8Prefix(g.pending)
	if cut > 0 && g.onToken != nil {
		g.onToken(validUTF8(g.pending[:cut]))
	}
	g.pending = append(g.pending[:0], g.pending[cut:]...)
	return true
}

func (g *generation) flush() {
	if len(g.pending) > 0 && g.onToken != nil {
		g.onToken(validUTF8(g.pending))
	}
	g.pending = nil
}

var backendOnce sync.Once

//export goTokenCallback
func goTokenCallback(h C.uintptr_t, piece *C.char, n C.int) C.int {
	gen := cgo.Handle(h).Value().(*generation)
	if gen.push(C.GoBytes(unsafe.Pointer(piece), n)) {
		return 0
	}
	return 1
}

//export goAbortCheck
func goAbortCheck(h C.uintptr_t) C.int {
	if cgo.Handle(h).Value().(*generation).ctx.Err() != nil {
		return 1
	}
	return 0
}

var ErrContextFull = errors.New("llamacpp: prompt exceeds context window")

func (g *Engine) ChatStream(ctx context.Context, msgs []llm.Message, _ []llm.ToolSpec, opts llm.Options, onToken func(string)) (llm.Response, error) {
	g.mu.Lock()
	defer g.mu.Unlock()
	if g.e == nil {
		return llm.Response{}, errors.New("llamacpp: engine closed")
	}
	if len(msgs) == 0 {
		return llm.Response{}, errors.New("llamacpp: no messages")
	}

	roles := make([]*C.char, len(msgs))
	contents := make([]*C.char, len(msgs))
	for i, m := range msgs {
		roles[i] = C.CString(chatRole(m.Role))
		contents[i] = C.CString(neutralize(m.Text))
	}
	defer func() {
		for i := range msgs {
			C.free(unsafe.Pointer(roles[i]))
			C.free(unsafe.Pointer(contents[i]))
		}
	}()

	gen := &generation{ctx: ctx, onToken: onToken}
	var text []byte
	collect := gen.onToken
	gen.onToken = func(s string) {
		text = append(text, s...)
		if collect != nil {
			collect(s)
		}
	}
	h := cgo.NewHandle(gen)
	defer h.Delete()

	errBuf := (*C.char)(C.calloc(errBufLen, 1))
	defer C.free(unsafe.Pointer(errBuf))
	var nPrompt, nGen C.int
	rc := C.gl_chat(g.e, (**C.char)(unsafe.Pointer(&roles[0])), (**C.char)(unsafe.Pointer(&contents[0])),
		C.int(len(msgs)), C.int(opts.MaxTokens), C.float(opts.Temperature), C.uintptr_t(h),
		&nPrompt, &nGen, errBuf, errBufLen)

	gen.flush()
	stop := llm.StopEnd
	switch rc {
	case 0:
	case C.GL_TRUNCATED:
		stop = llm.StopLength
	case C.GL_ERR_ABORTED:
		return llm.Response{}, ctx.Err()
	case C.GL_ERR_CONTEXT_FULL:
		return llm.Response{}, ErrContextFull
	default:
		return llm.Response{}, fmt.Errorf("llamacpp: %s", C.GoString(errBuf))
	}
	return llm.Response{
		Text:  string(text),
		Stop:  stop,
		Usage: llm.Usage{InputTokens: int(nPrompt), OutputTokens: int(nGen)},
	}, nil
}

func (g *Engine) Chat(ctx context.Context, msgs []llm.Message, tools []llm.ToolSpec, opts llm.Options) (llm.Response, error) {
	return g.ChatStream(ctx, msgs, tools, opts, nil)
}

func (g *Engine) Embed(ctx context.Context, texts []string) ([][]float32, error) {
	g.mu.Lock()
	defer g.mu.Unlock()
	if g.e == nil {
		return nil, errors.New("llamacpp: engine closed")
	}
	dim := int(C.gl_n_embd(g.e))
	errBuf := (*C.char)(C.calloc(errBufLen, 1))
	defer C.free(unsafe.Pointer(errBuf))
	h := cgo.NewHandle(&generation{ctx: ctx})
	defer h.Delete()
	out := make([][]float32, len(texts))
	for i, t := range texts {
		ct := C.CString(neutralize(t))
		vec := make([]float32, dim)
		rc := C.gl_embed(g.e, ct, (*C.float)(unsafe.Pointer(&vec[0])), C.int(dim), C.uintptr_t(h), errBuf, errBufLen)
		C.free(unsafe.Pointer(ct))
		if rc == C.GL_ERR_ABORTED {
			return nil, ctx.Err()
		}
		if rc != 0 {
			return nil, fmt.Errorf("llamacpp: %s", C.GoString(errBuf))
		}
		out[i] = vec
	}
	return out, nil
}

func chatRole(r llm.Role) string {
	switch r {
	case llm.RoleSystem, llm.RoleAssistant:
		return string(r)
	default:
		return "user"
	}
}
