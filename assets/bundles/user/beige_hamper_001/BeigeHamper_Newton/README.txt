Beige hamper - original scanned Gaussian appearance, rigid frame, elastic top rim and stiff fabric bag

Opening and use
Main file: BeigeHamper_Deformable.usd. Geometry, original Gaussian data, completion layers, continuous physics mesh,
region parameters and bindings are all inside the USD; no external textures.
Run open_newton.ps1 and open http://localhost:8093 in a browser.
On other machines install requirements.txt and run python run_deformable.py; CUDA by default, --device cpu also works
(slower).
"Drop in 4 folded clothing proxies" runs the filling test; "Press the top rim" applies a short downward force; "Empty
and restore scan pose" returns to the undeformed look.
"Tap the bag" applies a 1 N, 0.12 s side push to check that the stiffened bag settles naturally.
"Orbit", "Orbit along bottom edge", "Back" and "Bottom" are for inspection.
"Opaque fabric" enables a separate inner cover layer so gaps in scan coverage do not show through. Its colour comes
from the scan; the original scan points are not changed.
In your own Newton project use DeformableHamper(asset_path=...) and GaussianSkin(asset_path=...); cloth_lining.py
keeps the inner cover layer in sync.
The bundled loader code is required for per-region stiffness, fixed points, the rim's helper constraint and Gaussian
skinning. A generic USD import does not guarantee these custom behaviours.

Structure and physics scope
The two U-shaped side frames and four tube legs are rigid; tube diameter about 11 mm, inferred from the scanned frame
axes with distortion corrected.
The top rim is a stiff elastic band; the bag is a stiff triangle cloth shell whose bottom and sides share continuous
vertices; the top is open.
Bag bending stiffness is 3x the previous version and in-plane stretch and area stiffness are 50% higher; material
damping and an 8/s cloth-only velocity damping make residual sway after a tap die out faster. The bag still deforms
through contact and is not locked or forced back.
Newton VBD solves the bag, frame contact and four deformable clothing proxies together. Bag: 2,241 vertices, 4,416
triangles, 64 boundary edges only at the opening, no internal cracks.
This version is a fixed-frame filling test: the frame is attached to the world by a fixed joint and 24 bag points are
held by that fixture. It is not a hamper that can be lifted or pushed with two-way rigid-soft coupling.
The top rim uses a high-stiffness cloth band plus an XPBD compliant shape support; this is a simplification, not a
measured rim material.
Estimated mass: frame 0.70 kg total, bag and rim 0.35 kg total; friction 0.55.
deformable_config.json holds the tunable values. Mass, friction, elasticity and thickness cannot be derived from a
visual scan and are not calibrated; scan units are read as metres and were not checked against a physical tape
measure.
The coloured fillers are soft proxies for folded clothes, not scanned garments or yarn-level fabric.

Original scan data and repairs
Source: clothes_box.zip, a Gaussian-splat scene with 366,872 Gaussians.
The hamper subset has 40,200 original point records; their 17 float32 fields are stored byte-for-byte in
hamper_original.ply and in the USD's original fields.
Original record SHA256: ded63554b9bf749e465145c55be0ca6740c183e28b9481646c4d9ce9687935a9.
None of the 40,200 records are deleted, decimated or rewritten. The source has only SH degree-0 colour.
The repaired look hides 5,935 display points (ghosts, strays, damaged legs or the replaced bottom); the original
records are kept in full.
Bottom: 15,002 separate completion points; colour transferred from the scanned side fabric, keeping local shading and
reducing large-scale capture lighting. The real texture of the missing bottom cannot be recovered from this scan.
Legs: 20,256 separate completion points; straight tubes with round ends, coloured from the adjacent scanned legs and
faded into the original frame at the top.
A separate ClothOpacityLining inner layer is offset about 6 mm inward and coloured from the scan. A continuous opaque
mesh inset by 8 mm closes light leaks at the sides and bottom corners. Both layers deform with the same bag mesh and
add no collision. They fill coverage for an opaque fabric; they are not new scan data.
The outer layer keeps the scanned colour and folds; the runtime binding moves Gaussian positions and covariances. Very
thin Gaussian covariances get a tiny positive-definite fix for display only; the original scale/rotation values are
unchanged.
All completions are inferred and stored in separate layers; do not present them as captured points. Blur, lighting
and missing detail in the original scan cannot be recovered.
BeigeHamper_Original.usda restores the unrepaired scan look (needs BeigeHamper.usd in the same folder).
BeigeHamper.usd is the fully rigid reference with the bottom and leg repairs; python run_newton.py shows a free rigid
drop test.

Validation
deformable_validation.json: original records byte-identical, standalone USD has no missing dependencies, continuous
physics mesh, rigid visual points do not follow bag deformation, valid covariances, zero reset error.
Same 1 N, 0.12 s side push before and after stiffening: mean RMS speed of the bag sides 1.5-3 s after the tap drops
from about 41.60 mm/s to 0.188 mm/s (about 99.5% less). Full samples in bag_settling_validation.json; this is a
simulation comparison, not a material measurement.
Four-second fill vs. the empty bag at the same time: extra outward bulge of the lower bag p95 about 9.0 mm, max about
16.1 mm.
6 N, 0.35 s press on the front rim: peak displacement about 10.58 mm, back to about 0.091 mm 1.5 s after release.
Contact spacing: interaction distance 16 mm, extra detection distance 8 mm, neighbours within 35 mm in the rest
configuration filtered, to cover the offset between the Gaussian look and the inset cover surface. This is a numerical
safety gap, not a measured fabric thickness. In the fill check no clothing vertex and none of 2,432 surface samples
crossed the cover layer; minimum margin about 8 mm.
This shows the intended numerical behaviour (stiff bag can bulge, rim slightly elastic), not a real-world experiment.
deformable_empty_test.json and deformable_filled_test.json hold time series; the empty and filled state NPZ files
reproduce the comparison.
Fully rigid reference validation.json: 10 cm drop and a 7 cm ball passing through the opening, 4 s at 1200 Hz; max
instantaneous numerical contact penetration about 4.8 mm.
Environment: Newton 1.6, Warp 1.17, OpenUSD 26.3, Viser 1.0.26, MuJoCo 3.12.
runtime_setup.py limits OpenUSD parsing threads and uses an ASCII cache path for the Windows build.
The rigid reference disables MuJoCo midphase culling to avoid a reproduced compound contact issue; the soft version
uses VBD.

Rebuild and files
After changing soft-body parameters run python build_deformable_usd.py and restart the preview.
Rebuild the reference USD from the original subset: python build_asset.py (rebuilds the bottom and leg repairs), then
python build_deformable_usd.py.
Checks: python validate_asset.py; python newton_deformable.py --seconds 4; python newton_deformable.py --filled
--seconds 4; python validate_deformable.py.
repair_bottom.py, repair_feet.py, bottom_repair.json and feet_repair.json record the completion sources and rules.
gaussian_skin.py and cloth_lining.py handle scan skinning and the opaque cover; run_deformable.py is the interactive
entry point.
qa/final_*.png are the latest preview checks; other qa images are older comparisons.
The package holds only the selected hamper subset, not the whole room scan.

Newton docs: https://newton-physics.github.io/newton/latest/
