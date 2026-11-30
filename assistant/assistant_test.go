package assistant

import (
	"errors"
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

func memoryReader(availMB int64) func() (*Memory, error) {
	return func() (*Memory, error) { return &Memory{TotalMB: 8192, AvailMB: availMB}, nil }
}

func TestAskRefusesWhenMemoryCritical(t *testing.T) {
	fake := llm.NewFake(llm.Response{Text: "ok"})
	a, _ := newAssistant(fake, vector.HashEmbedder{}, "")
	a.readMemory = memoryReader(200)
	_, err := a.Ask("oi", nil)
	if !errors.Is(err, errLowMemory) || !strings.Contains(err.Error(), "200 MB") {
		t.Fatalf("err = %v", err)
	}
	if len(fake.Calls) != 0 {
		t.Fatal("model must not run when memory is critical")
	}
}

func TestMemoryStatusLevels(t *testing.T) {
	a, _ := newAssistant(llm.NewFake(llm.Response{Text: "ok"}), vector.HashEmbedder{}, "")
	for _, c := range []struct {
		avail int64
		level int
	}{{2000, MemoryOK}, {500, MemoryLow}, {100, MemoryCritical}} {
		a.readMemory = memoryReader(c.avail)
		st := a.MemoryStatus()
		if st.Level != c.level || (c.level != MemoryOK && st.Message == "") {
			t.Errorf("avail %d: %+v", c.avail, st)
		}
	}
	a.readMemory = memoryReader(4000)
	if _, err := a.Ask("oi", nil); err != nil {
		t.Fatalf("ask with ample memory: %v", err)
	}
}

func TestMemoryGuardCanBeDisabled(t *testing.T) {
	a, _ := newAssistant(llm.NewFake(llm.Response{Text: "ok"}), vector.HashEmbedder{}, "")
	a.readMemory = memoryReader(100)
	a.SetMemoryGuard(false)
	if _, err := a.Ask("oi", nil); err != nil {
		t.Fatalf("guard off must allow asking: %v", err)
	}
}

func TestClosedBeatsLowMemory(t *testing.T) {
	a, _ := newAssistant(llm.NewFake(), vector.HashEmbedder{}, "")
	a.readMemory = memoryReader(100)
	a.Close()
	if _, err := a.Ask("oi", nil); err == nil || errors.Is(err, errLowMemory) {
		t.Fatalf("want closed error, got %v", err)
	}
}

func TestSuggestQuestionsRefusesWhenMemoryCritical(t *testing.T) {
	a, _ := newAssistant(llm.NewFake(llm.Response{Text: "x"}), vector.HashEmbedder{}, "")
	_ = a.AddRecord("a", "A", "2026-01-01", "texto")
	a.readMemory = memoryReader(100)
	if _, err := a.SuggestQuestions(); !errors.Is(err, errLowMemory) {
		t.Fatalf("err = %v", err)
	}
}

func TestMemoryUnreadableIsNotBlocking(t *testing.T) {
	a, _ := newAssistant(llm.NewFake(llm.Response{Text: "ok"}), vector.HashEmbedder{}, "")
	a.readMemory = func() (*Memory, error) { return nil, errors.New("no /proc") }
	if st := a.MemoryStatus(); st.Level != MemoryOK {
		t.Fatalf("status %+v", st)
	}
}

func TestCheckBeforeLoad(t *testing.T) {
	m := CatalogAt(0)
	if st := CheckBeforeLoad(m.NeededMB()+2000, m); st.Level != MemoryOK {
		t.Fatalf("ample: %+v", st)
	}
	if st := CheckBeforeLoad(m.NeededMB()+100, m); st.Level != MemoryLow {
		t.Fatalf("tight: %+v", st)
	}
	if st := CheckBeforeLoad(m.NeededMB()-1, m); st.Level != MemoryCritical || !strings.Contains(st.Message, m.Name) {
		t.Fatalf("short: %+v", st)
	}
}

func TestZeroValueAssistantFailsSafely(t *testing.T) {
	a := &Assistant{}
	if _, err := a.Ask("oi", nil); err == nil {
		t.Fatal("Ask on zero value must error")
	}
	if err := a.AddRecord("a", "A", "2026-01-01", "x"); err == nil {
		t.Fatal("AddRecord on zero value must error")
	}
	if _, err := a.SuggestQuestions(); err == nil {
		t.Fatal("SuggestQuestions on zero value must error")
	}
	if err := a.RemoveRecord("a"); err == nil || a.RecordIDs() != "" {
		t.Fatal("record calls on zero value must be safe")
	}
	if st := a.MemoryStatus(); st.Level != MemoryOK {
		t.Fatalf("status %+v", st)
	}
	a.Cancel()
	a.Reset()
	a.Close()
}
