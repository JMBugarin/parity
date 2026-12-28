package balance

import (
	"context"
	"encoding/pem"
	"io"
	"log/slog"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"testing"
	"time"
)

// Kubernetes replaces the token of a running pod, and a pod with two addresses
// is in two slices.
func TestWatchEndpointSlices(t *testing.T) {
	tokens := make(chan string)
	srv := httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		select {
		case tokens <- r.Header.Get("Authorization"):
		case <-r.Context().Done():
		}
		_, _ = io.WriteString(w, `{"items":[
			{"ports":[{"name":"http","port":8000}],"endpoints":[
				{"addresses":["fd00::1"],"conditions":{"ready":true},"targetRef":{"name":"a"}}]},
			{"ports":[{"name":"http","port":8000}],"endpoints":[
				{"addresses":["10.0.0.2"],"conditions":{"ready":false,"terminating":true},"targetRef":{"name":"b"}},
				{"addresses":["10.0.0.1"],"conditions":{"ready":true},"targetRef":{"name":"a"}}]}]}`)
	}))
	defer srv.Close()

	dir := t.TempDir() + "/"
	defer func(old string) { serviceAccount = old }(serviceAccount)
	serviceAccount = dir
	write := func(name, text string) {
		if err := os.WriteFile(dir+name, []byte(text), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	write("ca.crt", string(pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: srv.Certificate().Raw})))
	host, port, _ := net.SplitHostPort(srv.Listener.Addr().String())
	t.Setenv("KUBERNETES_SERVICE_HOST", host)
	t.Setenv("KUBERNETES_SERVICE_PORT", port)

	p := NewPool(Options{})
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan error, 1)
	go func() {
		done <- WatchEndpointSlices(ctx, p, "ns", "svc", "http", time.Millisecond, slog.New(slog.DiscardHandler))
	}()
	defer func() { cancel(); <-done }()

	timeout := time.After(5 * time.Second)
	for _, token := range []string{"one", "two"} {
		write("token", token+"\n")
		for got := ""; got != "Bearer "+token; {
			select {
			case got = <-tokens:
			case <-timeout:
				t.Fatalf("no request with token %q", token)
			}
		}
	}
	rs := p.Replicas()
	if len(rs) != 2 || rs[0].URL() != "http://10.0.0.1:8000" || !rs[0].Eligible(time.Now()) || rs[1].Name() != "b" || !rs[1].isDraining() {
		t.Fatalf("got %d replicas: %+v", len(rs), rs)
	}
}
