Newton EKRAR - original scan, straight hang (v7)

Run open_ekrar_hanging_check.ps1 and open http://localhost:8094 in a browser,
or run python run_ekrar.py --port 8094 in a Newton Python environment with requirements.txt installed.
Main USD: EKRAR_Hanging_Clothes.usd. Newton dynamics need the bundled loader; opening the USD alone does not run the
VBD solver.

Display
The top of each garment keeps the original scan outline and folds instead of following the inferred contact mesh into
a visible back-bend. Both garments are placed in their scanned shape, tilted outward about 15 degrees; the visual then
follows the relative motion of the validated physics mesh.
The top ~80 mm of the display uses a local rigid fit that blends smoothly into the garment deformation by 180 mm, which
avoids sharp mesh creases. This is a Gaussian appearance binding; the Newton contact mesh, solver and parameters are
those of the validated v6.
All 2,544 physics nodes are dynamic and hang by collision and friction only; there are no pinned points.
The scene starts from a gravity-settled pose with zero velocity. Bending stiffness of the top ~25 mm is 12x that of the
body, decreasing smoothly to ~100 mm.
When the physics top leaves the hook, the display binding blends back to the regular soft binding between 40 and
180 mm from the hook; the fallen state matches v6.

Data kept and repairs
40,098 original Gaussian records: 12,930 black, 27,168 green.
The records in original_gaussians.ply and in the USD's source:rawFloat32Records are unchanged; nothing is removed or
resampled.
The display copy hides 58 black and 186 green stray points and shortens the long axis of 24 black and 4 green
abnormally elongated ellipsoids.
The local whitish-cast fix on the black front is kept. The preview can toggle original colours and the stray points
before cleanup.
No new collar, straps, transparent patches or extra Gaussian records are generated. The scan's resolution and blur are
kept.

Limits of physics and appearance
Contact-only hanging uses an approximate physics mesh; the display does not exactly match its rest shape.
Near the hooks the Gaussian display positions are locally pushed aside to avoid visible interpenetration; this is not an
extra Newton physics force.
The scanned top was gathered and hidden by a clamp, so the real neckline opening is not confirmed and panels, inner
layers and seams are not reconstructed.
The material is set to linen; 250 g per garment is an estimate, and friction, bending and other parameters are not
calibrated.
Scan metric coordinates and proportions are used as-is, without a physical tape measure, so this is not a fully
faithful cloth digital twin.

Validation and reproduction
v6 ran 16 s of contact hanging (with a light push at 3 s) and a 5 s fall after removing the stand.
v7 verifies the physics files by SHA256 and the ClothesSimulation class by syntax tree, confirming that the physics
configuration, mesh, settled pose and solver logic are unchanged; the v6 test was not re-run.
v7 display checks: saved states at start, 8 s, 16 s and after the fall; valid Gaussian positions/covariances; hanging
top shape change below 4 mm RMS; no display Gaussian centre inside the rod; fallen display identical to v6.
python verify_straight_display.py: portable physics fingerprint and display check.
python verify_fold_data.py: consistency of original records, USD and loader display.
python validate_fold.py and python check_long_fold.py: re-run the physics validation (needs a Newton/Warp GPU setup).
Results: ekrar_validation/straight_display_validation.json, data_fidelity.json, validation.json.
qa previews are offline renders of the asset files with the original stand mesh, base-colour textures and simplified
lighting, not browser screenshots.

Appearance binding files: straight_display.json, straight_display_reference.npz, relative_scan_binding.py.
Re-export the main USD: python export_straight_display.py.
Repackage: python package_straight.py.
straight_package_sha256.json holds the file checksums.
