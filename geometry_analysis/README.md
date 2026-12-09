# Detailed geometry measurements

This folder contains only the mesh-analysis core used by the new retrieval
pipeline: reconstruction/cleaning, sampled cross-sections, topology, surface-area
PCA, symmetry and uncertain protrusion/void heuristics. The older standalone Gemma
identity experiments and visualization scripts are not included.

Use tools/index_retrieval_geometry.py after installing requirements-geometry.txt
to attach the analysis to indexed runtime-export records. The exported office
database already contains this analysis. Search does not recalculate it.

The adapter records source hashes, configuration, local/world frame and warnings.
Invalid volume stays unknown. Non-watertight meshes and ambiguous cross-sections
can prevent reliable shape interpretation. Zero detected protrusions does not
prove a handle is absent. Geometric components and sampled sections are not
semantic machine parts. These algorithms do not establish object identity.
