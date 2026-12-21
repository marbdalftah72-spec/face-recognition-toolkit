# API-like interface

`ToolkitAPI.handle(method, path, payload=None) -> (status, body)` mirrors a
small REST API in-process. Bodies are JSON-serialisable dicts; successes
carry `{"ok": true, "synthetic_only": true, ...}`, failures carry
`{"ok": false, "error": <code>, "message": ..., "details": {...}}` with
HTTP-style statuses (400 validation, 403 consent, 404 not found,
409 duplicate).

| Method & path | Payload | Result |
| --- | --- | --- |
| `GET /health` | — | status + version |
| `GET /stats` | — | gallery stats + privacy summary |
| `GET /identities` | — | enrolled identities (id, label, templates) |
| `POST /identities/synthetic` | `{count, samples}` | 201, enrolled ids |
| `POST /identities` | identity dict (embeddings as vectors) | 201 |
| `GET /identities/{id}` | — | identity summary |
| `DELETE /identities/{id}` | — | deletion confirmation |
| `POST /consent` | `{consent_id, identity_id, purpose?}` | 201 consent record |
| `POST /consent/revoke` | `{consent_id}` | revoked record |
| `POST /verify` | `{identity_id, probe}` or `{identity_id, probe_index}` | verification result |
| `POST /identify` | `{probe}` or `{probe_index, top_k, threshold}` | ranked matches |
| `POST /evaluate` | `{n_identities, pairs_per_identity}` | verification + identification metrics |
| `GET /report` | — | Markdown report |
| `GET /audit` | — | audit events |

`probe_index` asks the synthetic generator for a fresh probe of that
identity — convenient for demos; `probe` accepts an explicit vector (or
`{"vector": [...], "quality": ...}` embedding dict) for experiments.

Mounting behind a real framework later is mechanical: parse the request,
call `handle`, serialise the body with the returned status.
