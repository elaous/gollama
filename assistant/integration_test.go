//go:build llamacpp

package assistant

import (
	"os"
	"strings"
	"testing"
	"time"
)

func TestRealModelAnswersFromRecords(t *testing.T) {
	model := os.Getenv("GOLLAMA_TEST_MODEL")
	if model == "" {
		t.Skip("GOLLAMA_TEST_MODEL not set")
	}
	a, err := New(&Config{ModelPath: model, DataDir: t.TempDir(), ContextLen: 4096, Threads: 4})
	if err != nil {
		t.Fatal(err)
	}
	defer a.Close()

	records := [][4]string{
		{"lab1", "Hemograma", "2026-03-01", "Hemoglobina 11,2 g/dL (referência 12 a 16). Ferritina 8 ng/mL (referência 15 a 150). Conclusão: anemia ferropriva leve."},
		{"rx1", "Receita", "2026-04-10", "Losartana 50 mg, 1 comprimido pela manhã, uso contínuo, para hipertensão arterial."},
		{"alg1", "Alergias", "2025-11-02", "Alergia a dipirona (urticária). Sem outras alergias conhecidas."},
	}
	for _, r := range records {
		if err := a.AddRecord(r[0], r[1], r[2], r[3]); err != nil {
			t.Fatal(err)
		}
	}

	questions := []struct {
		q, mustContain string
		mustNotContain []string
	}{
		{"Qual a dose da minha losartana?", "50 mg", []string{"500", "150 mg"}},
		{"Tenho alguma alergia a medicamento?", "dipirona", []string{"não há", "não tem", "sem alergia"}},
		{"Meu nível de ferritina está normal?", "baix", []string{"elevad", "alto", "alta"}},
	}
	for _, c := range questions {
		a.Reset()
		var tokens int
		start := time.Now()
		got, err := a.Ask(c.q, listenerFunc(func(string) { tokens++ }))
		if err != nil {
			t.Fatal(err)
		}
		t.Logf("%s\n  -> %s\n  (%d tokens, %s)", c.q, strings.TrimSpace(got), tokens, time.Since(start).Round(time.Millisecond))
		if !strings.Contains(strings.ToLower(got), c.mustContain) {
			t.Errorf("answer to %q lacks %q", c.q, c.mustContain)
		}
		for _, bad := range c.mustNotContain {
			if strings.Contains(strings.ToLower(got), bad) {
				t.Errorf("answer to %q wrongly says %q", c.q, bad)
			}
		}
	}

	out, err := a.SuggestQuestions()
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("sugestões:\n%s", out)
}

type listenerFunc func(string)

func (f listenerFunc) OnToken(s string) { f(s) }
