import pytest

from lumi.embeddings import dimension
from lumi.ingest import ingest_source
from lumi.migrate import migrate
from lumi.search import search
from lumi.store import Store
from tests.conftest import FakeEmbedder


def test_fresh_qdrant_gets_v1_behind_the_alias(store):
    assert store.live() == "lumi_chunks_v1"
    assert store.ensure() == "lumi_chunks_v1"


def test_migrate_builds_v2_and_keeps_v1(settings, store, embedder):
    ingest_source("handbook", settings, store, embedder)
    assert migrate(settings, store, embedder) == "lumi_chunks_v2"
    assert store.live() == "lumi_chunks_v2"
    assert store.count("lumi_chunks_v1") == 3  # kept for rollback
    assert search("parental leave", settings, store, embedder)[0]["title"] == "Parental leave"


def test_dimension_comes_from_the_embedding_model():
    assert dimension("bge-base-en-v1.5") == 768
    assert dimension("bge-m3") == 1024
    with pytest.raises(ValueError, match="MODELS"):
        dimension("no-such-model")


def test_migrate_to_a_larger_model_builds_a_collection_of_that_size(settings, qdrant, store):
    ingest_source("handbook", settings, store, FakeEmbedder(768))
    new_store = Store(qdrant, settings.collection_alias, dimension("bge-m3"))
    assert migrate(settings, new_store, FakeEmbedder(1024)) == "lumi_chunks_v2"
    assert qdrant.get_collection("lumi_chunks_v1").config.params.vectors.size == 768
    assert qdrant.get_collection("lumi_chunks_v2").config.params.vectors.size == 1024
    assert search("parental leave", settings, new_store, FakeEmbedder(1024))[0]["title"] == "Parental leave"
