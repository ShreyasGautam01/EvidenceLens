# ADR-0001: Embedding index generations

- **Status**: accepted
- **Context**: Vectors from different embedding models are not comparable. The
  original index stored an `embedding_model` per unit but search read every vector,
  so switching models could silently produce meaningless rankings.
- **Decision**: Units belong to an `index_generations` row identified by a config hash
  (model, revision, normalization, prefixes). Both lexical and dense search read only
  the active generation. A changed configuration is a hard error until
  `evidencelens index --rebuild` completes; activation is a single transaction after
  every document succeeds, and the previous generation stays active on failure.
  Unit ids are namespaced by generation so generations can coexist during a rebuild.
- **Consequences**: One rebuild is required after upgrading a database that predates
  generations. Disk usage temporarily doubles during a rebuild. Mixed-vector queries
  are impossible by construction, and the active generation is recorded in traces.
