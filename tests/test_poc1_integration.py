"""End-to-end PoC-1 check across artifact store, registry, and seed agents."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from pathlib import Path
from mesh_agents import keyword_lookup, seed_manifests
from mesh_artifacts import ArtifactIntegrityError, LocalArtifactStore
from mesh_contracts import PROTOCOL_VERSION, AgentManifest
from mesh_registry import CapabilityRegistry


def test_poc1_registry_catalog_and_artifact_verification(tmp_path: Path) -> None:
    """Seed agents register, resolve via catalog, and artifacts verify by sha256."""
    store = LocalArtifactStore(tmp_path / "artifacts")
    artifact_ref = store.put(b'{"mesh": "decomposed routing"}', name="glossary/keyword-index.json")

    manifests = seed_manifests()
    keyword_manifest = next(manifest for manifest in manifests if manifest.spec.id == keyword_lookup.spec.id)
    enriched = AgentManifest.model_validate(
        {
            "protocol_version": PROTOCOL_VERSION,
            "spec": {
                **keyword_manifest.spec.model_dump(mode="json"),
                "artifacts": [artifact_ref.model_dump(mode="json")],
            },
        }
    )

    with CapabilityRegistry(tmp_path / "registry.sqlite3") as registry:
        registry.register(enriched)
        for manifest in manifests:
            if manifest.spec.id != keyword_manifest.spec.id:
                registry.register(manifest)

        catalog = registry.catalog()
        assert "keyword_lookup" in {entry.task_type for entry in catalog}

        resolved = registry.resolve("keyword_lookup")
        assert resolved.id == "keyword_lookup"
        assert resolved.artifacts == [artifact_ref]

        stored_ref = resolved.artifacts[0]
        assert store.exists(stored_ref)
        content = store.get(stored_ref)
        assert b"decomposed routing" in content

        assert keyword_lookup.run({"keywords": ["mesh", "missing"]}) == {"matches": ["mesh"]}
        assert keyword_lookup.spec.runtime.kind == "inprocess"

        (store.root / "glossary" / "keyword-index.json").write_bytes(b"corrupted")
        with pytest.raises(ArtifactIntegrityError):
            store.get(stored_ref)
