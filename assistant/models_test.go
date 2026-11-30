package assistant

import (
	"os"
	"path/filepath"
	"testing"
)

func TestRecommendPicksLargestThatFits(t *testing.T) {
	cases := []struct {
		total, avail int64
		want         string
	}{
		{12288, 8000, "gemma3-4b"},
		{8192, 4400, "gemma3-4b"},
		{8192, 4000, "llama32-3b"},
		{4096, 3800, "llama32-3b"},
		{4096, 3000, "qwen3-1.7b"},
		{3072, 2700, "qwen3-1.7b"},
		{2048, 2300, "gemma3-1b"},
	}
	for _, c := range cases {
		m, err := Recommend(c.total, c.avail)
		if err != nil || m.ID != c.want {
			t.Errorf("Recommend(%d,%d) = %v, %v; want %s", c.total, c.avail, m, err, c.want)
		}
	}
}

func TestRecommendRejectsTinyDevice(t *testing.T) {
	for _, c := range [][2]int64{{1024, 800}, {8192, 1500}} {
		if _, err := Recommend(c[0], c[1]); err != errNoModelFits {
			t.Fatalf("Recommend(%d,%d) err = %v", c[0], c[1], err)
		}
	}
}

func TestRecommendedModelCarriesNoLoadWarning(t *testing.T) {
	for avail := int64(2000); avail < 10000; avail += 50 {
		m, err := Recommend(8192, avail)
		if err != nil {
			continue
		}
		if st := CheckBeforeLoad(avail, m); st.Level != MemoryOK {
			t.Fatalf("avail %d: recommended %s but status %+v", avail, m.ID, st)
		}
	}
}

func TestRecommendEmbedderUsesTotalMemory(t *testing.T) {
	if RecommendEmbedder(8192) == nil {
		t.Fatal("want embedder on 8 GB")
	}
	if RecommendEmbedder(4096) != nil {
		t.Fatal("want no embedder on 4 GB")
	}
	if RecommendEmbedder(6144) == nil || RecommendEmbedder(6143) != nil {
		t.Fatal("boundary at 6144 MB")
	}
}

func TestCatalogIsOrderedBestFirst(t *testing.T) {
	for i := 1; i < CatalogSize(); i++ {
		if CatalogAt(i).MinTotalMB > CatalogAt(i-1).MinTotalMB {
			t.Fatalf("catalog entry %d needs more memory than %d", i, i-1)
		}
	}
	for i := 1; i < CatalogSize(); i++ {
		if CatalogAt(i).NeededMB() > CatalogAt(i-1).NeededMB() {
			t.Fatalf("catalog entry %d needs more free memory than %d", i, i-1)
		}
	}
	if CatalogAt(-1) != nil || CatalogAt(CatalogSize()) != nil {
		t.Fatal("out-of-range index must return nil")
	}
}

func TestReadMeminfo(t *testing.T) {
	path := filepath.Join(t.TempDir(), "meminfo")
	data := "MemTotal:        7864320 kB\nMemFree:          100000 kB\nMemAvailable:    3145728 kB\n"
	if err := os.WriteFile(path, []byte(data), 0o600); err != nil {
		t.Fatal(err)
	}
	mem, err := readMeminfo(path)
	if err != nil || mem.TotalMB != 7680 || mem.AvailMB != 3072 {
		t.Fatalf("mem = %+v, err %v", mem, err)
	}
}

func TestReadMeminfoEdgeCases(t *testing.T) {
	cases := map[string]struct {
		data    string
		wantErr bool
		avail   int64
	}{
		"zero available is valid": {"MemTotal: 4096000 kB\nMemAvailable: 500 kB\n", false, 0},
		"missing MemAvailable":    {"MemTotal: 4096000 kB\n", true, 0},
		"missing MemTotal":        {"MemAvailable: 1000 kB\n", true, 0},
		"empty file":              {"", true, 0},
		"malformed value ignored": {"MemTotal: 4096000 kB\nMemAvailable: abc kB\n", true, 0},
		"tabs between fields":     {"MemTotal:\t4096000 kB\nMemAvailable:\t2048000 kB\n", false, 2000},
	}
	for name, c := range cases {
		path := filepath.Join(t.TempDir(), "meminfo")
		if err := os.WriteFile(path, []byte(c.data), 0o600); err != nil {
			t.Fatal(err)
		}
		mem, err := readMeminfo(path)
		if (err != nil) != c.wantErr {
			t.Errorf("%s: err = %v", name, err)
			continue
		}
		if err == nil && mem.AvailMB != c.avail {
			t.Errorf("%s: avail = %d, want %d", name, mem.AvailMB, c.avail)
		}
	}
}

func TestCheckBeforeLoadNilModel(t *testing.T) {
	if st := CheckBeforeLoad(4000, nil); st.Level != MemoryCritical {
		t.Fatalf("status %+v", st)
	}
}
