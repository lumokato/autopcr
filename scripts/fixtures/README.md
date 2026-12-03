# Docker archive runtime configuration comparison

LAB-209 run 47117987189 built ARM64 successfully, then stopped before regctl import at the strict archive.config versus image-inspect.Config comparison. The terminated runner did not retain those two objects, so its exact differing keys cannot be recovered from the existing log.

## Locally reproduced cause class

Moby v28.0.4 `image.NewFromJSON` decodes OCI config into `container.Config`; `daemon/images/image_inspect.go` returns that typed Config. Unlike OCI config, container.Config has non-omitempty string, boolean, slice and map fields. JSON roundtripping through this exact Go type materializes absent fields as empty strings, false or null.

Sources, checked 2026-12-03:
- https://github.com/moby/moby/blob/v28.0.4/api/types/container/config.go
- https://github.com/moby/moby/blob/v28.0.4/image/image.go
- https://github.com/moby/moby/blob/v28.0.4/daemon/images/image_inspect.go
- https://github.com/moby/moby/blob/v28.0.4/image/tarexport/save.go (exports original RawJSON)

`fixtures/moby28-runtime-config.json` contains an explicitly labelled OCI probe and the actual output of encoding/json decoding/re-encoding through github.com/docker/docker/api/types/container.Config at v28.0.4+incompatible. Dependencies used docker/go-connections v0.5.0 and moby/docker-image-spec v1.3.1, matching Moby's vendor versions. The fixture is not a recovered application image or failed-run output.

Minimal reproduction in a temporary Go module requiring those versions:

```go
package main
import("encoding/json";"os";"github.com/docker/docker/api/types/container")
func main(){var v struct{Config container.Config `json:"config"`};if err:=json.NewDecoder(os.Stdin).Decode(&v);err!=nil{panic(err)};json.NewEncoder(os.Stdout).Encode(v.Config)}
```

Input is a JSON object with config equal to the fixture's archive object. Actual materialized fields in this probe: Hostname, Domainname, User, AttachStdin/Stdout/Stderr, Tty, OpenStdin, StdinOnce, Image, Volumes, Entrypoint and OnBuild. A separate real Docker 29.1.3/containerd import/inspect of the same metadata-only fixture did not add these defaults; Docker 29 behavior does not reproduce the Docker 28 representation. The isolated temporary probe image was removed after inspection; no application image was built.

## Fix and retained checks

Normalize only Moby's documented non-omitempty fields to their exact Go zero value before comparing the full objects. Missing User equals an empty string, not null or a nonempty user. Missing Cmd equals null, not an empty array or changed command. Every unknown key and all nonzero settings still compare strictly, including ordered arrays, environment, labels, health checks, mounts and security settings.

Original archive bytes remain untouched: config digest, platform, revision and rootfs/layer identity checks stay in front of import, and published registry config must equal the archive content digest. Mismatch diagnostics emit only allowlisted top-level field names, unknown fields as `(unknown)`, never values or arbitrary field names.

Run `node --test scripts/test-ci-registry.mjs` locally. Tests cover actual Moby28 roundtrip, complete archive verification, wrong platform/revision/layers/digest/tag/runtime, command order and null distinctions, changed runtime/security settings, unknown keys and sanitized diagnostics. This fixes the locally reproduced representation mismatch; another differing runtime key in a future run will still fail safely with a useful field classification.
