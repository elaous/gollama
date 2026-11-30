package main

import (
	"log"
	"os"

	"gioui.org/app"

	"github.com/elaous/gollama/assistant"
	"github.com/elaous/gollama/mobile"
)

func main() {
	a, err := assistant.New(&assistant.Config{
		ModelPath:      os.Getenv("GOLLAMA_MODEL"),
		EmbedModelPath: os.Getenv("GOLLAMA_EMBED_MODEL"),
		DataDir:        os.Getenv("GOLLAMA_DATA"),
	})
	if err != nil {
		log.Fatal(err)
	}

	go func() {
		w := new(app.Window)
		w.Option(app.Title("Gollama"))
		if err := mobile.New(askerAdapter{a}).Run(w); err != nil {
			log.Fatal(err)
		}
		a.Close()
		os.Exit(0)
	}()
	app.Main()
}

type askerAdapter struct{ a *assistant.Assistant }

func (s askerAdapter) Ask(q string, l interface{ OnToken(string) }) (string, error) {
	return s.a.Ask(q, l)
}

func (s askerAdapter) Cancel() { s.a.Cancel() }

func (s askerAdapter) MemoryWarning() string {
	if st := s.a.MemoryStatus(); st.Level == assistant.MemoryLow {
		return st.Message
	}
	return ""
}
