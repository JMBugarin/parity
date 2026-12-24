package checker

import "testing"

func TestCompareTokens(t *testing.T) {
	want := []int{1, 2, 3, 4, 5}
	cases := map[string][]int{
		"":               {1, 2, 3, 4, 5},
		"lost":           {1, 2, 4, 5},
		"duplicated":     {1, 2, 3, 3, 4, 5},
		"reordered":      {1, 3, 2, 4, 5},
		"diverged":       {1, 2, 9, 9, 9},
		"extra_tokens":   {1, 2, 3, 4, 5, 6},
		"missing_tokens": {1, 2, 3},
		"inserted":       {1, 2, 7, 3, 4, 5},
	}
	for kind, got := range cases {
		v := CompareTokens(got, want)
		switch {
		case kind == "" && v != nil:
			t.Errorf("identical streams: %v", v)
		case kind != "" && (v == nil || v.Kind != kind):
			t.Errorf("%v: got %v", got, v)
		}
	}
}

func TestStopCut(t *testing.T) {
	pieces := []string{"go ", "ST", "OP", " now"}
	if i, cut, s := StopCut(pieces, []string{"STOP"}, false); i != 2 || cut != 3 || s != "STOP" {
		t.Fatalf("got %d %d %q", i, cut, s)
	}
	if i, cut, _ := StopCut(pieces, []string{"STOP"}, true); i != 2 || cut != 7 {
		t.Fatalf("include: %d %d", i, cut)
	}
	if i, _, _ := StopCut(pieces, []string{"nope"}, false); i != -1 {
		t.Fatal("false match")
	}
}
