One-off network generation scripts (GeoJSON -> SUMO files). Run from this folder, then copy the
generated `*.xml` / `block_sections.json` into `../../network/` and rebuild `railway.net.xml` with netconvert.

`railway_graph_extractor.py` still contains hard-coded absolute paths from your Mac in its `__main__`.
