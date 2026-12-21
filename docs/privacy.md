# Privacy model

Although no real person is ever processed, the toolkit implements — and
tests — the controls a responsible biometric system needs, so the patterns
are concrete rather than aspirational:

| Control | Implementation |
| --- | --- |
| Lawful basis / consent | `ConsentRegistry.grant` required before enrollment (`require_consent=True` by default); records carry purpose and optional expiry |
| Revocation | `revoke()` takes effect immediately: verification returns a consent-denied result and identification excludes the identity |
| Retention | `RetentionPolicy.purge_expired(gallery)` deletes identities older than `retention_days` |
| Auditability | `AuditLog` appends sequenced events for enroll / add_template / verify / identify / remove / clear |
| Data minimisation | Metadata is scalar-only; keys like password/token/phone/document ids are rejected; `redact_metadata` masks sensitive keys in outputs |
| Pseudonymisation | `anonymize_id` gives stable salted-hash pseudonyms for reporting |
| Scope guardrail | `synthetic_only` cannot be disabled; `Identity(synthetic=False)` raises |

Reports state the synthetic-data notice, and HTML generation escapes all
content. If you adapt this code for any real-world study, treat these
controls as a starting checklist, not compliance: real biometric processing
requires a lawful basis, impact assessment, security review and jurisdiction
specific legal advice.
