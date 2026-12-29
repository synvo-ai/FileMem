"""Load a hashed empirical cell registry into a ``CellRegistry``.

Fail closed: the artifact hash, the contract hash and every certificate must re-validate
through ``CellCertificate.from_assessment`` (which recomputes the Wilson bounds from the counts).
A cell measured on a non-external cohort can never load as qualified. Loading grants no
authority and does not turn a fallback capability label into a certificate.
"""

import json
from pathlib import Path

from filemem.knowledge.calibration.calibrated_policy import CellCertificate, CellRegistry
from filemem.knowledge.calibration.cell_contract import CONTRACT_SHA256, IDENTITY_FIELDS, digest

SCHEMA = "filemem.cell-registry/1"
EXTERNAL_ROLE = "external_primary"


def _fail(message):
    raise ValueError(message)


def registry_sha256(artifact):
    return digest({k: v for k, v in artifact.items() if k != "registry_sha256"})


def registry_from_artifact(artifact):
    if not isinstance(artifact, dict) or artifact.get("schema") != SCHEMA:
        _fail("not a cell registry artifact")
    if artifact.get("registry_sha256") != registry_sha256(artifact):
        _fail("cell registry hash does not match its content")
    if artifact.get("contract_sha256") != CONTRACT_SHA256:
        _fail("cell registry was built against a different contract")
    if artifact.get("identity_fields") != list(IDENTITY_FIELDS):
        _fail("cell registry identity fields differ from the contract")
    certificates = artifact.get("certificates")
    if not isinstance(certificates, list):
        _fail("cell registry lacks certificates")
    built = []
    for row in certificates:
        if not isinstance(row, dict):
            _fail("malformed certificate row")
        identity = row.get("identity")
        if not isinstance(identity, list):
            _fail("certificate identity must be a list")
        cert = CellCertificate.from_assessment(row.get("cell_id"), tuple(identity), row.get("assessment"))
        if cert.qualified and row.get("cohort_role") != EXTERNAL_ROLE:
            _fail("only an external primary cohort can load a qualified cell")
        built.append(cert)
    if artifact.get("qualified_cells") != sum(c.qualified for c in built):
        _fail("qualified cell count contradicts the certificates")
    return CellRegistry(built)


def load_cell_registry(path):
    """Read, hash-check and validate a registry file; raises ValueError on any defect."""
    try:
        artifact = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("cannot read cell registry artifact") from exc
    return registry_from_artifact(artifact)


__all__ = ["load_cell_registry", "registry_from_artifact", "registry_sha256"]
