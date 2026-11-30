package assistant

import "fmt"

const (
	MemoryOK       = 0
	MemoryLow      = 1
	MemoryCritical = 2
)

const (
	runtimeLowMB      = 600
	runtimeCriticalMB = 300
	loadMarginMB      = 512
)

type MemoryStatus struct {
	Level    int
	Message  string
	AvailMB  int64
	NeededMB int64
}

// CheckBeforeLoad reports whether the device has room to load the model.
func CheckBeforeLoad(availMB int64, m *Model) *MemoryStatus {
	if m == nil {
		return &MemoryStatus{Level: MemoryCritical, AvailMB: availMB, Message: "Nenhum modelo selecionado."}
	}
	needed := m.NeededMB()
	st := &MemoryStatus{AvailMB: availMB, NeededMB: needed}
	switch {
	case availMB < needed:
		st.Level = MemoryCritical
		st.Message = fmt.Sprintf("Memória insuficiente para o modelo %s: há %d MB livres e são necessários cerca de %d MB. Feche outros aplicativos ou escolha um modelo menor.", m.Name, availMB, needed)
	case availMB < needed+loadMarginMB:
		st.Level = MemoryLow
		st.Message = fmt.Sprintf("Pouca memória livre para o modelo %s (%d MB livres, cerca de %d MB necessários). O aplicativo pode ficar lento ou ser encerrado pelo sistema.", m.Name, availMB, needed)
	}
	return st
}

// MemoryStatus reports the device's current free memory while the model is loaded.
func (a *Assistant) MemoryStatus() *MemoryStatus {
	if a.readMemory == nil {
		return &MemoryStatus{}
	}
	mem, err := a.readMemory()
	if err != nil {
		return &MemoryStatus{}
	}
	return runtimeStatus(mem.AvailMB)
}

func runtimeStatus(availMB int64) *MemoryStatus {
	st := &MemoryStatus{AvailMB: availMB}
	switch {
	case availMB < runtimeCriticalMB:
		st.Level = MemoryCritical
		st.Message = fmt.Sprintf("Memória quase esgotada (%d MB livres). Feche outros aplicativos antes de continuar; o sistema pode encerrar este aplicativo.", availMB)
	case availMB < runtimeLowMB:
		st.Level = MemoryLow
		st.Message = fmt.Sprintf("Pouca memória livre (%d MB). As respostas podem ficar lentas.", availMB)
	}
	return st
}
