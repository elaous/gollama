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

func TestSuggestQuestionsNeedsRecords(t *testing.T) {
	a, err := newAssistant(llm.NewFake(), vector.HashEmbedder{}, "")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := a.SuggestQuestions(); err == nil {
		t.Fatal("want error without records")
	}
}
