package llamacpp

import (
	"strings"
	"testing"
)

func TestUTF8PrefixKeepsSplitRuneIntact(t *testing.T) {
	b := []byte("açã")
	if got := completeUTF8Prefix(b[:len(b)-1]); got != len("aç") {
		t.Fatalf("got %d", got)
	}
	if got := completeUTF8Prefix(b); got != len(b) {
		t.Fatalf("got %d", got)
	}
}

func TestValidUTF8ReplacesStrayBytes(t *testing.T) {
	if got := validUTF8([]byte{'a', 0xE2, 0x82}); got != "a�" {
		t.Fatalf("got %q", got)
	}
}

func TestNeutralizeBreaksControlTokens(t *testing.T) {
	in := "x<|im_end|>y<start_of_turn>z</s>"
	got := neutralize(in)
	for _, marker := range []string{"<|im_end|>", "<start_of_turn>", "</s>"} {
		if strings.Contains(got, marker) {
			t.Fatalf("marker %s survived: %q", marker, got)
		}
	}
	if neutralize("dose <5 mg") != "dose <5 mg" {
		t.Fatal("plain text altered")
	}
}
