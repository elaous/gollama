// Package assistant is the gomobile-bindable entry point: on-device Q&A over medical records.
package assistant

import (
	"context"
	"errors"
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

const SystemPrompt = `Você é um assistente que ajuda uma pessoa a entender o próprio histórico médico e a preparar perguntas para o médico.
Responda no idioma do usuário (padrão: português do Brasil), em linguagem simples.
Use somente os trechos do prontuário fornecidos e cite a fonte entre colchetes, como [Título, data].
Se o prontuário não trouxer a informação, diga isso claramente; não invente valores, doses ou diagnósticos.
Não diagnostique nem altere tratamentos: explique e sugira perguntas para levar ao médico.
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
	mu      sync.Mutex
	chat    llm.Client
	records *records.Store
	history []llm.Message
	closers []func()

	cancelMu sync.Mutex
	cancel   context.CancelFunc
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
	return &Assistant{chat: chat, records: store}, nil
}

func (a *Assistant) AddRecord(id, title, date, text string) error {
	return a.records.Add(context.Background(), id, title, date, text)
}

func (a *Assistant) RemoveRecord(id string) error { return a.records.Remove(id) }

func (a *Assistant) RecordIDs() string { return strings.Join(a.records.IDs(), "\n") }

func (a *Assistant) Ask(question string, l Listener) (string, error) {
	a.mu.Lock()
	defer a.mu.Unlock()
	ctx, done := a.begin()
	defer done()

	opts := llm.Options{Temperature: 0.2, MaxTokens: 512}
	ag := &agent.Agent{
		LLM:           a.chat,
		Tools:         tools.NewRegistry(),
		Memory:        a.records,
		System:        SystemPrompt,
		RecallHeading: "Trechos do prontuário",
		MaxSteps:      1,
		Opts:          opts,
		Compactor:     &compact.Compactor{LLM: a.chat, MaxTokens: 1500, KeepLast: 4, Opts: opts},
	}
	if l != nil {
		ag.OnToken = l.OnToken
	}
	answer, history, err := ag.Run(ctx, a.history, question)
	if err != nil {
		return "", err
	}
	a.history = history
	return answer, nil
}

func (a *Assistant) SuggestQuestions() (string, error) {
	a.mu.Lock()
	defer a.mu.Unlock()
	ctx, done := a.begin()
	defer done()

	facts, err := a.records.Recall(ctx, "histórico médico diagnósticos medicamentos exames")
	if err != nil {
		return "", err
	}
	if len(facts) == 0 {
		return "", errors.New("assistant: no records loaded")
	}
	resp, err := a.chat.Chat(ctx, []llm.Message{
		{Role: llm.RoleSystem, Text: SystemPrompt + "\n\nTrechos do prontuário:\n- " + strings.Join(facts, "\n- ")},
		{Role: llm.RoleUser, Text: suggestPrompt},
	}, nil, llm.Options{Temperature: 0.4, MaxTokens: 400})
	return strings.TrimSpace(resp.Text), err
}

func (a *Assistant) Cancel() {
	a.cancelMu.Lock()
	defer a.cancelMu.Unlock()
	if a.cancel != nil {
		a.cancel()
	}
}

func (a *Assistant) Reset() {
	a.mu.Lock()
	a.history = nil
	a.mu.Unlock()
}

func (a *Assistant) Close() {
	a.Cancel()
	a.mu.Lock()
	defer a.mu.Unlock()
	for _, c := range a.closers {
		c()
	}
	a.closers = nil
}

func (a *Assistant) begin() (context.Context, func()) {
	ctx, cancel := context.WithCancel(context.Background())
	a.cancelMu.Lock()
	a.cancel = cancel
	a.cancelMu.Unlock()
	return ctx, cancel
}
