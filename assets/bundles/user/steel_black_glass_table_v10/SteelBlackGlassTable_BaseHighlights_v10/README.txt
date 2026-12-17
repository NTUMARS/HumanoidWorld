Small round table, steel frame and black glass - base ring with original scan highlights (v10)

Entry points
SteelGlassTable.usd: default repaired display (v10). All 56,860 Gaussians kept; outward trails and abnormal surface
bumps trimmed; the steel frame keeps the original scan colour and shading; black glass reflection is a separate layer.
SteelGlassTable_Original.usd: standalone original look with all original Gaussian attributes, extra reflection off, no
external dependencies.
SteelGlassTable_Original.usda: switches the main USD in this folder to the original look.
SourceScan_AllGaussians.usd: the full source scan, 467,828 Gaussians, including environment and excluded floaters.
source_original.ply: byte-for-byte copy of the source PLY. table_original.ply: the 56,860 unmodified original records.

Base ring (v10)
Only the base ring differs from v9; the 45,051 display records of the top, outer top ring and two braces are
byte-identical to v9. Glass and steel optical layer parameters are unchanged and the fitted steel reflection stays off
by default.
The base ring is regenerated from the original records with the same 0.1995-0.2135 m radial range as the top outer
ring, keeping more of the original highlight shapes and limiting trails that leave the ring.
All 11,809 base ring points are kept; all 7,425 points brighter than 0.8 keep their original colour and opacity. The
brightness threshold is used only for auditing, not for removing or recolouring points.
No Gaussians are added or removed and no opacity is set to zero. The original Gaussians and full source scan are
unchanged.
appearance=scan_repaired_v9 switches back to the v9 repaired display exactly; the browser has a "v9 base ring"
comparison option.
v10 repair data SHA256: 9cbdc9340e56386006bf3cceacdc7884680f2e2748efa00207bf039ececf2dca
Rebuild: python build_base_highlights_v10.py; check: python validate_base_v10.py.
backups/before_base_highlights_v10 holds the v9 repair data; qa/v10 holds highlight audits, base ring and overall
comparisons and browser checks.
Collision, mass and inertia are the unchanged physics model and were not recalibrated.

Repaired display
The repair adds or removes no Gaussians and zeroes no opacity. Every point keeps its source index, SH0 colour and
opacity. Some centres, scales and orientations are changed: centres that stray from the table are pulled toward the
fitted ring, brace sections and glass plate, lateral trails are limited, and scan detail along the structure is kept.
30,549 centres move by more than 0.1 micrometre and 52,239 covariances are adjusted; median displacement about
0.025 mm, p90 about 3.17 mm, max about 41.84 mm. Details in repair_report.json.
The original 17 float32 fields are stored in source:rawFloat32Records; repaired records are in
repair:derivedFloat32Records and table_repaired.npy.
The repaired display is a visual cleanup, not a parameter-faithful scan or measured geometry. The original is kept and
can be switched back.

USD variants
The /Table appearance variant: scan_repaired is the repaired shape, scan_original the original.
Defaults photoGlass=on, photoSteel=off. Glass reflection and fitted steel reflection switch independently; the steel
layer is optional and off by default.
Glass reflection uses a low-roughness black material with opacity 0.86 to reduce the cloudy reflections of the scan;
some scan texture stays visible.
Optical layers are separate fitted meshes with no physics; the scan colour and opacity are not changed for them.
Gaussian, transparent material and lighting support differ between renderers. The browser uses a separate reflection
overlay pass; the USD uses standard UsdPreviewSurface.
Photos are only a reference: a single photo cannot recover exact reflections, measured materials, hidden geometry or
absolute size.

Preview
Run the Newton launcher script with PowerShell and open http://127.0.0.1:8096/.
New environment: Python 3.12/3.13, pip install -r requirements.txt, then python run_newton.py.
"Display version" switches between the repaired version, original v8, pre-cleanup v7, outer excluded points only and
the full source scan. Selecting the original turns reflections off; the repaired version enables only black glass
reflection.
Orbit views of the whole table, base ring and braces are available.

Data sources
56,860 points kept; 673 outer centres, 421 external floaters and 816 floor/background points are excluded. Every index
file is kept and the full source can recover all records. The table body plus the three exclusion sets cover all
58,770 points of the original region.
Full source SHA256: 01e1892fc14398624e745bab79c09f8a998692161ae603109d0b8b976463c2bf
Original table records SHA256: 5bd385434d87691534f585ac0cef20793690469627128eff777c57831080d29a
v9 repair records SHA256: b973b6ba25cbbd58b45f488e6b646df94abfef12654c14294fd08adec721f24c

Physics and validation
Metres, kilograms, Z up; 131 colliders, base ring open in the middle.
Mass about 2.7248 kg, assuming 1 mm steel walls and 5 mm glass; size, mass and friction are not calibrated.
Newton 1.6.0 / MuJoCo 3.12; CPU, dt=1/1200 s. Robot and table must share one builder / solver for two-way contact.
validate_repair_v9.py checks byte-identical original records, both Gaussian display attribute sets, the standalone
original USD, all 56,860 points kept, unchanged colour, opacity and physics, USD compliance and a real Newton import.
Physics tests passed on this unchanged model: rest, 10 cm drop, glass supporting a ball with the base ring open, short
side push.
qa/v9 has 8 overall views, 4 base ring views, glass front/back comparisons and browser screenshots.

Rebuild and rollback
python build_repaired_display_v9.py rebuilds the v9 repair; python validate_repair_v9.py validates it; python
render_repair_v9_qa.py regenerates the Gaussian geometry comparisons.
backups/before_repaired_display_v9 holds the v8 data and scripts.
The main, standalone original and full source USDs load independently. Original.usda references the main file.
checksums.json verifies the package.
