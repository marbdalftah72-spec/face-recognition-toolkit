"""API-like in-process interface.

``ToolkitAPI.handle(method, path, payload)`` mirrors a small REST API
(status code + JSON-serialisable body) without opening a socket, so the
contract can be unit-tested and later mounted behind any web framework.
Routes:

    GET    /health
    GET    /stats
    GET    /identities
    POST   /identities            {identity_id,label,embeddings,consent_id}
    POST   /identities/synthetic  {count,samples}
    GET    /identities/{id}
    DELETE /identities/{id}
    POST   /consent               {consent_id,identity_id}
    POST   /consent/revoke        {consent_id}
    POST   /verify                {identity_id,probe|probe_index}
    POST   /identify              {probe|probe_index,top_k}
    POST   /evaluate              {n_identities,pairs_per_identity}
    GET    /report
    GET    /audit
"""

from . import __version__
from .config import ToolkitConfig
from .errors import (ConsentError, DuplicateError, NotFoundError, ToolkitError,
                     ValidationError)
from .models import Embedding, Identity
from .pipeline import RecognitionPipeline
from .privacy import privacy_summary

_STATUS = {NotFoundError: 404, DuplicateError: 409, ConsentError: 403,
           ValidationError: 400}


class ToolkitAPI:
    def __init__(self, config=None, pipeline=None):
        self.pipeline = pipeline or RecognitionPipeline(config or ToolkitConfig())
        self.gallery = self.pipeline.gallery

    # -- helpers -------------------------------------------------------------
    def _probe(self, payload):
        if "probe" in payload and payload["probe"] is not None:
            return Embedding.from_dict(payload["probe"])
        if "probe_index" in payload:
            return self.pipeline.generator.make_probe(
                int(payload["probe_index"]),
                noise=float(payload.get("noise", 0.08)))
        raise ValidationError("payload needs 'probe' (vector) or 'probe_index'")

    @staticmethod
    def _ok(body, status=200):
        return status, {"ok": True, "synthetic_only": True, **body}

    # -- routing ---------------------------------------------------------------
    def handle(self, method, path, payload=None):
        payload = dict(payload or {})
        method = str(method).upper()
        path = "/" + str(path).strip("/")
        try:
            return self._dispatch(method, path, payload)
        except ToolkitError as exc:
            status = next((code for cls, code in _STATUS.items()
                           if isinstance(exc, cls)), 400)
            return status, {"ok": False, **exc.to_dict()}
        except (KeyError, TypeError, ValueError) as exc:
            return 400, {"ok": False, "error": "bad_request",
                         "message": str(exc), "details": {}}

    def _dispatch(self, method, path, payload):
        parts = [p for p in path.split("/") if p]
        if method == "GET" and path == "/health":
            return self._ok({"status": "healthy", "version": __version__})
        if method == "GET" and path == "/stats":
            return self._ok({"gallery": self.gallery.stats(),
                             "privacy": privacy_summary(
                                 self.pipeline.consents, self.pipeline.audit,
                                 self.gallery)})
        if method == "GET" and path == "/identities":
            return self._ok({"identities": [
                {"identity_id": i.identity_id, "label": i.label,
                 "templates": i.template_count}
                for i in self.gallery.list_identities()]})
        if method == "POST" and path == "/identities/synthetic":
            created = self.pipeline.enroll_synthetic(
                int(payload.get("count", 10)), int(payload.get("samples", 3)))
            return self._ok({"enrolled": [i.identity_id for i in created]}, 201)
        if method == "POST" and path == "/identities":
            identity = Identity.from_dict(payload)
            self.gallery.enroll(identity)
            return self._ok({"identity_id": identity.identity_id}, 201)
        if len(parts) == 2 and parts[0] == "identities":
            if method == "GET":
                identity = self.gallery.get(parts[1])
                return self._ok({"identity": {
                    "identity_id": identity.identity_id,
                    "label": identity.label,
                    "templates": identity.template_count,
                    "metadata": identity.metadata}})
            if method == "DELETE":
                self.gallery.remove(parts[1])
                return self._ok({"deleted": parts[1]})
        if method == "POST" and path == "/consent":
            record = self.pipeline.consents.grant(
                payload["consent_id"], payload["identity_id"],
                purpose=payload.get("purpose", "synthetic-research"))
            return self._ok({"consent": record.to_dict()}, 201)
        if method == "POST" and path == "/consent/revoke":
            record = self.pipeline.consents.revoke(payload["consent_id"])
            return self._ok({"consent": record.to_dict()})
        if method == "POST" and path == "/verify":
            result = self.gallery.verify(self._probe(payload),
                                         payload["identity_id"],
                                         payload.get("threshold"))
            return self._ok({"verification": result.to_dict()})
        if method == "POST" and path == "/identify":
            result = self.gallery.identify(self._probe(payload),
                                           payload.get("top_k"),
                                           payload.get("threshold"))
            return self._ok({"identification": result.to_dict()})
        if method == "POST" and path == "/evaluate":
            metrics = self.pipeline.evaluate(
                int(payload.get("n_identities", 20)),
                int(payload.get("pairs_per_identity", 5)))
            return self._ok({"verification": metrics["verification"],
                             "identification": {
                                 k: v for k, v in metrics["identification"].items()
                                 if k != "cmc"}})
        if method == "GET" and path == "/report":
            return self._ok({"report_markdown": self.pipeline.report()})
        if method == "GET" and path == "/audit":
            return self._ok({"events": self.pipeline.audit.export()})
        return 404, {"ok": False, "error": "route_not_found",
                     "message": f"no route for {method} {path}", "details": {}}
