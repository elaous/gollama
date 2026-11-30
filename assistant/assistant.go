// Package assistant is the gomobile-bindable entry point: on-device Q&A over medical records.
package assistant

import (
	"context"
	"errors"
	"fmt"
	"path/filepath"
	"strings"
	"sync"

	"github.com/elaous/gollama/internal/agent"
	"github.com/elaous/gollama/internal/compact"
	"github.com/elaous/gollama/internal/llamacpp"
	"github.com/elaous/gollama/internal/llm"
	"github.com/elaous/gollama/internal/records"
	"github.com/elaous/gollama/internal/tools"
	"github.com/elaous/gollama/internal/vector"
)

const SystemPrompt = `Você é um assistente que ajuda uma pessoa a entender o próprio histórico médico.
Responda no idioma do usuário (padrão: português do Brasil), em linguagem simples e em poucas frases.
Use somente os trechos do prontuário fornecidos. Ao citar, copie o título e a data exatamente como aparecem entre colchetes, por exemplo [Hemograma, 2026-03-01].
Ao falar de um exame, copie o valor e a faixa de referência do trecho e compare os números com cuidado: valor abaixo da faixa é "baixo", acima é "alto", dentro é "normal". Não reinterprete nem contradiga a conclusão escrita no trecho.
Se o prontuário não trouxer a informação, diga isso claramente; nunca invente valores, doses ou diagnósticos.
Não diagnostique nem altere tratamentos. Só sugira perguntas para o médico se o usuário pedir.
Em caso de sintomas graves ou urgentes, oriente a procurar atendimento de emergência (SAMU 192).`

const suggestPrompt = `Com base no prontuário, liste de 5 a 8 perguntas objetivas que a pessoa pode fazer ao médico na próxima consulta. Uma por linha, sem numeração.`

type Listener interface {
	OnToken(token string)
}

type Config struct {
	ModelPath      string
	EmbedModelPath string
	DataDir        string
	ContextLen     int
	Threads        int
}

type Assistant struct {
	askMu      sync.Mutex
	readMemory func() (*Memory, error)
	raw        llm.Client
	chat       llm.Client
	records    *records.Store
	closers    []func()

	stateMu sync.Mutex
	history []llm.Message
	epoch   int
	closed  bool
	active  map[int]activeCall
	nextID  int
}

type activeCall struct {
	cancel context.CancelFunc
	isAsk  bool
}

type truncationNotice struct{ inner llm.Client }

const truncatedSuffix = "\n[resposta cortada]"

func (t truncationNotice) Chat(ctx context.Context, msgs []llm.Message, tools []llm.ToolSpec, opts llm.Options) (llm.Response, error) {
	resp, err := t.inner.Chat(ctx, msgs, tools, opts)
	if err == nil && resp.Stop == llm.StopLength {
		resp.Text += truncatedSuffix
	}
	return resp, err
}

func (t truncationNotice) ChatStream(ctx context.Context, msgs []llm.Message, tools []llm.ToolSpec, opts llm.Options, onToken func(string)) (llm.Response, error) {
	st, ok := t.inner.(llm.Streamer)
	if !ok {
		return t.Chat(ctx, msgs, tools, opts)
	}
	resp, err := st.ChatStream(ctx, msgs, tools, opts, onToken)
	if err == nil && resp.Stop == llm.StopLength {
		resp.Text += truncatedSuffix
		if onToken != nil {
			onToken(truncatedSuffix)
		}
	}
	return resp, err
}

func New(cfg *Config) (*Assistant, error) {
	if cfg == nil || cfg.ModelPath == "" || cfg.DataDir == "" {
		return nil, errors.New("assistant: ModelPath and DataDir are required")
	}
	chat, err := llamacpp.Open(llamacpp.Options{ModelPath: cfg.ModelPath, ContextLen: cfg.ContextLen, Threads: cfg.Threads})
	if err != nil {
		return nil, err
	}
	closers := []func(){chat.Close}

	var embedder vector.Embedder = vector.HashEmbedder{}
	if cfg.EmbedModelPath != "" {
		e, err := llamacpp.Open(llamacpp.Options{ModelPath: cfg.EmbedModelPath, ContextLen: 512, Threads: cfg.Threads, Embeddings: true})
		if err != nil {
			chat.Close()
			return nil, err
		}
		closers = append(closers, e.Close)
		embedder = e
	}
	a, err := newAssistant(chat, embedder, filepath.Join(cfg.DataDir, "records.json"))
	if err != nil {
		for _, c := range closers {
			c()
		}
		return nil, err
	}
	a.closers = closers
	return a, nil
}

func newAssistant(chat llm.Client, embedder vector.Embedder, recordsPath string) (*Assistant, error) {
	store, err := records.New(embedder, recordsPath, 4, 0.1)
	if err != nil {
		return nil, err
	}
	return &Assistant{readMemory: ReadMemory, raw: chat, chat: truncationNotice{chat}, records: store, active: map[int]activeCall{}}, nil
}

func (a *Assistant) AddRecord(id, title, date, text string) error {
	ctx, done, err := a.begin(false)
	if err != nil {
		return err
	}
	defer done()
	return a.records.Add(ctx, id, title, date, text)
}

func (a *Assistant) RemoveRecord(id string) error { return a.records.Remove(id) }

func (a *Assistant) RecordIDs() string { return strings.Join(a.records.IDs(), "\n") }

var ErrLowMemory = errors.New("assistant: memória insuficiente")

func (a *Assistant) Ask(question string, l Listener) (string, error) {
	if st := a.MemoryStatus(); st.Level == MemoryCritical {
		return "", fmt.Errorf("%w: %s", ErrLowMemory, st.Message)
	}
	ctx, done, err := a.begin(true)
	if err != nil {
		return "", err
	}
	defer done()
	a.askMu.Lock()
	defer a.askMu.Unlock()
	if ctx.Err() != nil {
		return "", ctx.Err()
	}

	opts := llm.Options{Temperature: 0, MaxTokens: 512}
	ag := &agent.Agent{
		LLM:           a.chat,
		Tools:         tools.NewRegistry(),
		Memory:        a.records,
		System:        SystemPrompt,
		RecallHeading: "Trechos do prontuário",
		MaxSteps:      1,
		Opts:          opts,
		Compactor:     &compact.Compactor{LLM: a.raw, MaxTokens: 1500, KeepLast: 4, Opts: opts},
	}
	if l != nil {
		ag.OnToken = l.OnToken
	}
	a.stateMu.Lock()
	history := append([]llm.Message(nil), a.history...)
	epoch := a.epoch
	a.stateMu.Unlock()
	answer, history, err := ag.Run(ctx, history, question)
	if err != nil {
		return "", err
	}
	a.stateMu.Lock()
	if a.epoch == epoch {
		a.history = history
	}
	a.stateMu.Unlock()
	return answer, nil
}

func (a *Assistant) SuggestQuestions() (string, error) {
	ctx, done, err := a.begin(true)
	if err != nil {
		return "", err
	}
	defer done()
	a.askMu.Lock()
	defer a.askMu.Unlock()

	facts := a.records.Overview(8)
	if len(facts) == 0 {
		return "", errors.New("assistant: no records loaded")
	}
	resp, err := a.raw.Chat(ctx, []llm.Message{
		{Role: llm.RoleSystem, Text: SystemPrompt + "\n\nTrechos do prontuário:\n- " + strings.Join(facts, "\n- ")},
		{Role: llm.RoleUser, Text: suggestPrompt},
	}, nil, llm.Options{Temperature: 0.4, MaxTokens: 400})
	if err != nil {
		return "", err
	}
	return strings.TrimSpace(resp.Text), nil
}

func (a *Assistant) Cancel() {
	a.stateMu.Lock()
	defer a.stateMu.Unlock()
	for _, c := range a.active {
		if c.isAsk {
			c.cancel()
		}
	}
}

func (a *Assistant) cancelAll() {
	a.stateMu.Lock()
	defer a.stateMu.Unlock()
	for _, c := range a.active {
		c.cancel()
	}
}

func (a *Assistant) Reset() {
	a.Cancel()
	a.stateMu.Lock()
	a.history = nil
	a.epoch++
	a.stateMu.Unlock()
}

func (a *Assistant) Close() {
	a.stateMu.Lock()
	if a.closed {
		a.stateMu.Unlock()
		return
	}
	a.closed = true
	closers := a.closers
	a.closers = nil
	a.stateMu.Unlock()
	a.cancelAll()
	for _, c := range closers {
		c()
	}
}

func (a *Assistant) begin(isAsk bool) (context.Context, func(), error) {
	a.stateMu.Lock()
	defer a.stateMu.Unlock()
	if a.closed {
		return nil, nil, errors.New("assistant: closed")
	}
	ctx, cancel := context.WithCancel(context.Background())
	id := a.nextID
	a.nextID++
	a.active[id] = activeCall{cancel: cancel, isAsk: isAsk}
	return ctx, func() {
		a.stateMu.Lock()
		delete(a.active, id)
		a.stateMu.Unlock()
		cancel()
	}, nil
}
