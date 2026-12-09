# CLIP object retrieval and Gemma reranking

This repository contains only the new object-search pipeline. It runs Python,
CLIP, the question interface and Ollama on one Windows computer. No VPN or remote
server is needed. The default model is the already selected `gemma3:12b` at
`http://127.0.0.1:11434`, with a 4096-token request context.

## Run on the new PC

1. Copy/extract the complete private transfer package to a normal folder under
   your user account, for example `Documents\ObjectRetrieval`. Do not run inside
   the ZIP file.
2. Install **Python 3.13, 64-bit**, for your user account if needed. The installer
   is available from https://www.python.org/downloads/windows/. A global/admin
   Python installation is not required.
3. Keep the Ollama Windows application running. `gemma3:12b` must already be
   downloaded. The model was tested for GPU loading on your new PC, but this
   repository does not install or download an Ollama model.
4. Double-click **Setup_Local.cmd** once. It creates a private `.venv` and installs
   Python dependencies. This requires internet for packages, but no administrator
   access. If the copied CLIP files are already present, no CLIP download occurs.
5. Double-click **Open_Object_Search.cmd**. Type a question and click Search.

The interface defaults to the complete office archive, with 163 exported objects
and five isolated views each. Choose CLIP only for fast retrieval or a Gemma
evidence mode for reranking. Grouping and detailed-only geometry are supported.
Select a row to see its screenshot, stored analysis and Gemma-stated reason.

Ollama runs Gemma on the GPU when supported. This pipeline deliberately keeps the
same CPU ONNX CLIP checkpoint/preprocessing as the existing experiments. It does
not silently change encoders, use a different model or contact the old Mac server.

## What goes into Git

Tracked: Python sources, relevant Unity C# integrations, dependency lists, example
settings, pinned CLIP download manifest, tests and these instructions.

Ignored: `data/`, `model/`, `results/`, local settings, virtual environments,
caches, SQLite files and transfer ZIPs. No Unity project, old mapping launcher,
iterative-elimination experiments, caption decoder or previous reports are copied
into this repository.

The **private transfer ZIP** also includes the ignored office data and CLIP files
so the new PC can run the existing experiment. A Git clone alone does not include
those files. Copy them privately from the transfer package into `data/` and
`model/` before running setup. To use another dataset, export/index it explicitly.
No reference answers are used to choose a search result.

## Portability

`data/office/portable.sqlite3` is the immutable transfer snapshot. During setup
and launch, `tools/prepare_local_data.py` creates `objects.sqlite3` with paths
resolved to the local extracted folder. Moving the folder rebuilds these paths.
The original prototype database is untouched. Numeric geometry, group signatures,
image hashes, CLIP model ID and embedding bytes are preserved. Evidence snapshot
hashes change when file references are rebased, which is recorded in local-paths
metadata. Historical source paths retained in audit text are provenance only.

Archived runtime object IDs apply to the captured export, not another Unity Play
session. They cannot resolve live objects through the stable-ID Unity registry.

`mapping-settings.json` is created from the example if missing. It is ignored by
Git. To change the local model later, edit only `model.model` there. Searches and
exact Gemma requests/responses are saved under `results/`.

## Pipeline

1. Indexed isolated screenshots provide stored per-view CLIP image embeddings.
2. A text query is encoded with the matching CLIP text encoder.
3. Cosine scores retrieve objects, with optional exact geometry/UV/material/texture
   grouping. Candidate count selects groups when grouping is enabled.
4. Gemma compares anonymous candidates using selected evidence sources. Geometry
   defaults to detailed analysis only, with no silent basic-geometry fallback.
5. Fixed response slots, complete ranks, citation ownership and a consistent
   selected/uncertain decision are validated. Invalid replies preserve CLIP's
   original result explicitly. A group selection does not identify a unique member.

Gemma's reasons are model statements, not independently verified facts. Detailed
geometry contains heuristics and known limitations, including missed handles and
unknown profiles on open meshes. Neither a high CLIP score nor a fluent reason
establishes identity.

## Optional preprocessing and Unity integration

For fresh runtime metadata and isolated captures, `tools/prepare_runtime_retrieval.py`
creates a manifest. `semantic_search.py index ... --encode` indexes it. Install
`requirements-geometry.txt` in the same `.venv` to run
`tools/index_retrieval_geometry.py` using the existing `geometry_analysis` module.
No Unity Editor or geometry dependencies are required just to search the copied
office data.

The optional `unity/Runtime` scripts go under a Unity project's Assets folder.
Scripts under `unity/Editor` must go under Assets/Editor. These are reusable capture,
export and stable-ID search-client helpers, not an entire Unity project. Do not
install second copies of scripts already present. Static gameplay source-analysis
tools are outside this repository. Existing interaction evidence can be supplied
as JSON to the retrieval importer. Runtime/build behavior of the new NPC client
still needs in-game validation.

## Development checks

Install `requirements-dev.txt` into `.venv`, then run `python -m pytest tests -q`.
Tests simulate some model replies and do not establish recognition accuracy.
The CLIP assets come from `Xenova/clip-vit-base-patch32`, revision and SHA256 hashes
recorded in `config/clip-model-manifest.json`, based on OpenAI CLIP ViT-B/32.
# Combined five-view experiment

Restart `Open_Object_Search.cmd` after updating the code. The Method list now includes:

- **CLIP only - combined 5-view image** compares the query with one image embedding per object.
- **CLIP + Gemma: combined 5-view images** uses that retrieval and sends the selected objects' combined PNGs to Gemma. This method supplies CLIP scores and the object images, without numeric geometry, UV colour statistics or relationships.

Each square PNG contains all five original views in a three-column, two-row layout. The sixth slot is blank. It contains no object names or labels. The database records the image path, hash, five source view hashes and its separate embedding. Original methods still use the five original embeddings.

The first combined search automatically builds the images and embeddings under `data/office/combined-views`. Later searches reuse them. This also works with the existing office data package, so no new data download is required. Images are sent to Ollama as base64 PNG data, not filesystem paths. Start with two candidate groups because images consume model context.

Combining views does not guarantee improvement. CLIP resizes the entire square to its input resolution, making each view smaller. Keep both methods for comparison. Missing five-view sets are reported in `build-summary.json` and are not silently replaced with individual images. Moving the data folder may require automatic regeneration of derived embeddings.
