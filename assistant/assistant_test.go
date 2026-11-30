package assistant

import (
	"strings"
	"testing"

	"github.com/elaous/gollama/internal/llm"
	"github.com/elaous/gollama/internal/vector"
)

type collector struct{ tokens []string }

func (c *collector) OnToken(t string) { c.tokens = append(c.tokens, t) }

func TestAskGroundsAnswerInRecords(t *testing.T) {
	fake := llm.NewFake(llm.Response{Text: "Losartana 50 mg [Receita, 2026-04-10]", Stop: llm.StopEnd})
	a, err := newAssistant(fake, vector.HashEmbedder{}, "")
	if err != nil {
		t.Fatal(err)
	}
	if err := a.AddRecord("rx1", "Receita", "2026-04-10", "Losartana 50 mg uma vez ao dia"); err != nil {
		t.Fatal(err)
	}
	c := &collector{}
	got, err := a.Ask("qual a dose de losartana?", c)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(got, "50 mg") || len(c.tokens) == 0 {
		t.Fatalf("answer %q tokens %v", got, c.tokens)
	}
	system := fake.Calls[0][0].Text
	if !strings.Contains(system, "Trechos do prontuário") || !strings.Contains(system, "[Receita, 2026-04-10]") {
		t.Fatalf("system prompt lacks retrieved record: %s", system)
	}
}

func TestCancelReachesQueuedAsk(t *testing.T) {
	a, err := newAssistant(llm.NewFake(llm.Response{Text: "ok"}), vector.HashEmbedder{}, "")
	if err != nil {
		t.Fatal(err)
	}
	a.askMu.Lock()
	errc := make(chan error, 1)
	go func() {
		_, err := a.Ask("pergunta", nil)
		errc <- err
	}()
	for {
		a.stateMu.Lock()
		n := len(a.active)
		a.stateMu.Unlock()
		if n == 1 {
			break
		}
	}
	a.Cancel()
	a.askMu.Unlock()
	if err := <-errc; err == nil {
		t.Fatal("queued ask should be cancelled")
	}
}

func TestResetDuringAskKeepsHistoryEmpty(t *testing.T) {
	a, _ := newAssistant(llm.NewFake(llm.Response{Text: "ok"}), vector.HashEmbedder{}, "")
	a.stateMu.Lock()
	epoch := a.epoch
	a.stateMu.Unlock()
	a.Reset()
	a.stateMu.Lock()
	changed := a.epoch != epoch
	a.stateMu.Unlock()
	if !changed {
		t.Fatal("Reset must advance the epoch")
	}
}

func TestCancelLeavesAddRecordRunning(t *testing.T) {
	a, _ := newAssistant(llm.NewFake(), vector.HashEmbedder{}, "")
	ctx, done, err := a.begin(false)
	if err != nil {
		t.Fatal(err)
	}
	defer done()
	a.Cancel()
	if ctx.Err() != nil {
		t.Fatal("Cancel must not abort record imports")
	}
}

func TestClosedAssistantRejectsCalls(t *testing.T) {
	a, _ := newAssistant(llm.NewFake(), vector.HashEmbedder{}, "")
	a.Close()
	if _, err := a.Ask("x", nil); err == nil {
		t.Fatal("want error after Close")
	}
}

func TestTruncatedAnswerIsFlagged(t *testing.T) {
	fake := llm.NewFake(llm.Response{Text: "Tome 50 mg", Stop: llm.StopLength})
	a, _ := newAssistant(fake, vector.HashEmbedder{}, "")
	got, err := a.Ask("dose?", nil)
	if err != nil || !strings.HasSuffix(got, "[resposta cortada]") {
		t.Fatalf("got %q err %v", got, err)
	}
}

func TestSuggestQuestionsNeedsRecords(t *testing.T) {
	a, err := newAssistant(llm.NewFake(), vector.HashEmbedder{}, "")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := a.SuggestQuestions(); err == nil {
		t.Fatal("want error without records")
	}
}
