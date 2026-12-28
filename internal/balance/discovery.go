package balance

import (
	"cmp"
	"context"
	"crypto/tls"
	"crypto/x509"
	"encoding/json"
	"fmt"
	"log/slog"
	"net"
	"net/http"
	"net/url"
	"os"
	"slices"
	"strconv"
	"strings"
	"time"
)

// ParseStatic reads "name=url,name=url" (or bare URLs, named by position).
func ParseStatic(spec string) ([]Endpoint, error) {
	var eps []Endpoint
	for i, part := range strings.Split(spec, ",") {
		part = strings.TrimSpace(part)
		if part == "" {
			continue
		}
		name, u, ok := strings.Cut(part, "=")
		if !ok {
			name, u = fmt.Sprintf("replica-%d", i), part
		}
		if _, err := url.ParseRequestURI(u); err != nil {
			return nil, fmt.Errorf("replica %q: %w", part, err)
		}
		eps = append(eps, Endpoint{Name: name, URL: strings.TrimRight(u, "/"), Ready: true})
	}
	if len(eps) == 0 {
		return nil, fmt.Errorf("no replicas in %q", spec)
	}
	return eps, nil
}

// WatchDNS resolves a headless-service name on an interval. Each address is
// one replica; addresses that disappear start draining.
func WatchDNS(ctx context.Context, p *Pool, hostport, scheme string, every time.Duration, log *slog.Logger) {
	host, port, err := net.SplitHostPort(hostport)
	if err != nil {
		log.Error("dns discovery", "err", err)
		return
	}
	var last []string
	t := time.NewTicker(every)
	defer t.Stop()
	for {
		addrs, err := net.DefaultResolver.LookupHost(ctx, host)
		if err != nil && ctx.Err() == nil {
			log.Warn("dns lookup failed", "host", host, "err", err)
		}
		if err == nil {
			slices.Sort(addrs)
			if !slices.Equal(addrs, last) {
				var eps []Endpoint
				for _, a := range addrs {
					eps = append(eps, Endpoint{Name: a, URL: scheme + "://" + net.JoinHostPort(a, port), Ready: true})
				}
				p.Update(eps)
				log.Info("replicas changed", "addresses", addrs)
				last = addrs
			}
		}
		select {
		case <-ctx.Done():
			return
		case <-t.C:
		}
	}
}

// serviceAccount is where Kubernetes puts a pod's credentials.
var serviceAccount = "/var/run/secrets/kubernetes.io/serviceaccount/"

// WatchEndpointSlices polls the Kubernetes API for a Service's
// EndpointSlices. Unlike DNS it sees the terminating condition, so a pod in
// its grace period drains instead of vanishing.
func WatchEndpointSlices(ctx context.Context, p *Pool, namespace, service, port string, every time.Duration, log *slog.Logger) error {
	ca, err := os.ReadFile(serviceAccount + "ca.crt")
	if err != nil {
		return fmt.Errorf("endpointslice discovery needs a service account: %w", err)
	}
	pool := x509.NewCertPool()
	pool.AppendCertsFromPEM(ca)
	hc := &http.Client{Timeout: 5 * time.Second, Transport: &http.Transport{TLSClientConfig: &tls.Config{RootCAs: pool, MinVersion: tls.VersionTLS12}}}
	api := "https://" + net.JoinHostPort(os.Getenv("KUBERNETES_SERVICE_HOST"), os.Getenv("KUBERNETES_SERVICE_PORT"))
	u := fmt.Sprintf("%s/apis/discovery.k8s.io/v1/namespaces/%s/endpointslices?labelSelector=%s", api, namespace,
		url.QueryEscape("kubernetes.io/service-name="+service))
	var last string
	t := time.NewTicker(every)
	defer t.Stop()
	for {
		eps, err := fetchSlices(ctx, hc, u, port)
		if err != nil && ctx.Err() == nil {
			log.Warn("endpointslice poll failed", "err", err)
		}
		if err == nil {
			key := fmt.Sprint(eps)
			if key != last {
				p.Update(eps)
				log.Info("replicas changed", "endpoints", key)
				last = key
			}
		}
		select {
		case <-ctx.Done():
			return nil
		case <-t.C:
		}
	}
}

type sliceList struct {
	Items []struct {
		Ports []struct {
			Name string `json:"name"`
			Port int    `json:"port"`
		} `json:"ports"`
		Endpoints []struct {
			Addresses  []string `json:"addresses"`
			Conditions struct {
				Ready       *bool `json:"ready"`
				Serving     *bool `json:"serving"`
				Terminating *bool `json:"terminating"`
			} `json:"conditions"`
			TargetRef *struct {
				Name string `json:"name"`
			} `json:"targetRef"`
		} `json:"endpoints"`
	} `json:"items"`
}

func fetchSlices(ctx context.Context, hc *http.Client, u, port string) ([]Endpoint, error) {
	// The kubelet replaces the token before it expires.
	token, err := os.ReadFile(serviceAccount + "token")
	if err != nil {
		return nil, err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, u, nil)
	if err != nil {
		return nil, err
	}
	req.Header.Set("Authorization", "Bearer "+strings.TrimSpace(string(token)))
	resp, err := hc.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("endpointslices: %s", resp.Status)
	}
	var sl sliceList
	if err := json.NewDecoder(resp.Body).Decode(&sl); err != nil {
		return nil, err
	}
	var eps []Endpoint
	for _, it := range sl.Items {
		portNum := 0
		for _, pt := range it.Ports {
			if pt.Name == port || strconv.Itoa(pt.Port) == port || port == "" {
				portNum = pt.Port
				break
			}
		}
		if portNum == 0 {
			continue
		}
		for _, ep := range it.Endpoints {
			if len(ep.Addresses) == 0 {
				continue
			}
			is := func(b *bool, def bool) bool {
				if b == nil {
					return def
				}
				return *b
			}
			name := ep.Addresses[0]
			if ep.TargetRef != nil && ep.TargetRef.Name != "" {
				name = ep.TargetRef.Name
			}
			term := is(ep.Conditions.Terminating, false)
			eps = append(eps, Endpoint{
				Name:        name,
				URL:         "http://" + net.JoinHostPort(ep.Addresses[0], strconv.Itoa(portNum)),
				Ready:       is(ep.Conditions.Ready, true),
				Terminating: term,
			})
		}
	}
	// A pod can be in two slices: for a moment, or with its IPv4 and its IPv6
	// address.
	slices.SortStableFunc(eps, func(a, b Endpoint) int {
		return cmp.Or(strings.Compare(a.Name, b.Name), strings.Compare(a.URL, b.URL))
	})
	return slices.CompactFunc(eps, func(a, b Endpoint) bool { return a.Name == b.Name }), nil
}
