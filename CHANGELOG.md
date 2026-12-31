# Changelog

Compiled from the GitHub release notes, pull requests and git history. Dates
are those of the GitHub releases.

Bugs that produced wrong results without any visible error are marked
**Wrong results**, with the versions they affected and what to redo. Several
of them looked plausible on screen, so files and figures made with an affected
version are worth checking.

## 5.1.8 — 2026-12-31

From a multi-agent deep-debug audit of the entire plugin (#38).

### Wrong results

- **Wrong results, up to 5.1.7: after a geometry optimization or relaxed scan step that rotated the molecule during alignment, the final SCF was seeded with the unrotated AO density matrix and did not check `mf.converged`.** Non-trivial Kabsch rotations no longer feed a misaligned density matrix, `_run_final_scf` / `_relaxed_point_scf` require SCF convergence before accepting or reverting, and `_run_frequency` now checks the gradient whenever the final SCF failed to converge or landed on another electronic state.
- **Wrong results, up to 5.1.7: broken-symmetry initial guesses drained beta density only on atom 1,** which failed whenever atom 1 sat on a symmetry element (such as central O in O₃ or symmetric stretches) and destabilized SCF when atom 1 was heavy. Both runtime and generated `pyscf_input.py` now use atom-order-independent HOMO–LUMO orbital mixing (with a non-center fallback).
- **Wrong results, up to 5.1.7: relaxed scans crossing the Coulson–Fischer point relaxed the transition geometry on the restricted surface yet marked the broken-symmetry energy as converged,** and `_scan_point_scf` could discard a converged broken-symmetry solution for an unconverged symmetric one. Relaxed scans now re-optimize on the lower broken-symmetry surface and mark persistent mismatches unconverged; scan SCF keeps a converged broken-symmetry solution over an unconverged symmetric one.
- **Wrong results, up to 5.1.7: `PropertyWorker.orbital_index` mapped `"SOMO-n"` to core MO `#n`** (matching `"MO"` inside `"SOMO"`), ROHF/ROKS `"HOMO"` resolved to the SOMO instead of the highest doubly occupied orbital, non-Aufbau holes were mislabeled as `"HOMO"`, and fractional occupations were rounded in `_spin_density_matrices`. All four are fixed.
- **Wrong results, up to 5.1.7: Auto Detect ignored MoleditPy's recorded charge/multiplicity (`get_charge_and_multiplicity()`), `_xyz_charge`, and RDKit radical electrons** (setting triplet O₂ / carbenes to Singlet), and closing the dialog left stale `"charge"`/`"spin"` in settings when those keys were already stored.
- **Wrong results, up to 5.1.7: loading an XYZ structure inherited the formal charge of any unrelated editor molecule with the same atom count** (for example turning neutral N₂ into `[N+][N+]` when O₂²⁺ was open), and checkpoint loads did not forward `mol.charge`. Element composition is now verified and checkpoint charges are forwarded; isotope labels are also preserved across connectivity-changing optimizations.
- **Wrong results, up to 5.1.7: Run did not pause an active scan animation before reading coordinates,** manual loads of non-optimization folders bypassed the `job_status.json` problem check and logged `"Optimized geometry loaded automatically."`, and cube geometry-mismatch checks ignored atomic numbers (and did not verify ESP/density pairs matched each other).
- **Wrong display, up to 5.1.7:** negative TDDFT excitation energies reported negative oscillator strengths instead of `"n/a"`, `TddftTable` defaulted missing keys to `0.0000`, thermochemistry rows for `S_tot`/`Cv_tot` without an explicit unit defaulted to `"Eh"` instead of `"Eh/K"`, `EnergyDiagramDialog` hover vs click disagreed on overlapping levels, and custom MO / numbered ESP pair disabling disagreed with `PropertyWorker`.

### Fixed

- **Crash:** complex oscillator strengths from unstable TDDFT/TDHF ground states no longer crash `_save_tddft` with `TypeError` (nor 0-D complex scalars for `nstates=1`).
- **Crash:** PyVista `remove_actor(..., render=False)` is now used in cleanup paths across `vis.py`, `vis_tab.py`, and `freq_vis.py` so VTK does not render during dialog teardown.
- **Crash:** `CaptureStdOut` no longer fails with `EBADF` under `pythonw.exe`; `EnergyDiagramDialog` clamps drag-zoom and guards non-finite energies; `FreqVisualizer.save_as_gif` converts RGB screenshots to RGBA and keeps `_gif_stopped` across modal dialogs; `ScanResultDialog.on_unit_changed` handles empty results; `VisTab.on_load_finished` guards `None` Mulliken charges/dipole; cube parsing and scan I/O use UTF-8 explicitly.
- **Lifecycle & concurrency:** fixed queued-signal Stop/`closeEvent` races, 100 ms `closeEvent` log spam, concurrent `LoadWorker`/`_auto_load` vs running `PySCFWorker`, `ScanDialog` measurement-mode restore/highlight/timer leaks, `register_window("settings", ...)` reload handling, Cancel/Save-As cancel on unsaved projects, unified `freq_vis`/`freq_dock` teardown with `restore_view()`, and `ScanResultDialog.save_gif` detached timer restart.
- **Script parity & edge cases:** fixed `pyscf_input.py` missing `solvent` import, rigid-scan `start_positions` reset, relaxed-scan unconverged seeding / `g_scanner` guard / `actual_val`, `job_status.json` `scf_converged`/`all_converged` metadata, `run_relaxed_scan` `last_good_chk` seeding, `_read_structure` PDB detection (`"ATOM  "`/`"HETATM"`), `mol.atom_pure_symbol(i)`, `count_proper_rotations` antipodal guard, checkpoint-less auxiliary folder loading, `FreqVisualizer` `Freq Scale` outside animation controls, CODATA 2018 scan constants, and `graph_tooltip` `None` coordinate guard.

## 5.1.7 — 2026-12-29

### Fixed

- MoleditPy now knows when a structure has no bond orders, only single bonds from the
  distances: it no longer offers to optimize it with them, and its analysis takes the
  properties from the atoms.

## 5.1.6 — 2026-12-25

- Scan results: the box shown for the point under the mouse was cut off at the right
  and top edges of the graph. It now opens on the side where it fits.
- The box stayed open after the mouse had left the graph.

## 5.1.5 — 2026-12-23

From a second full review of the plugin.

- **Wrong results, up to 5.1.4: the rotational symmetry number was too low for rounded or slightly imperfect geometries**, for example 3 instead of 12 for CH₄ or 2 instead of 12 for benzene, which made G too low by 0.7 to 1.9 kcal/mol in the cases tested. The proper rotations are now counted directly. Point groups Th, O and I work too; for an exact Th geometry the thermochemistry failed. Free energies of symmetric molecules are worth checking: the log and the thermochemistry table show the number used.
- **Wrong results, up to 5.1.4: with Enable Symmetry, a geometry that is not stationary could be called "consistent with a minimum"** (CH₄, NH₃, benzene and other molecules with a threefold or higher axis). The gradient could not be computed there, and only a hidden message said so.
- **Wrong results, up to 5.1.4: the final energy of a relaxed scan point could belong to another SCF solution than the one its geometry was optimized for.** The two are compared now, with a warning if they still differ.
- **Wrong results, up to 5.1.4: Run used the geometry from before an edit if the frequency viewer had been opened,** even with its window already closed. The viewer put the old coordinates back into the editor. It now draws a copy and never changes the molecule in the editor.
- **Wrong results, up to 5.1.4: saving a project, or an undo step, while a vibration was playing stored the displaced structure.**
- **Wrong results, up to 5.1.4: with "Dynamic Bonds" on, the scan viewer replaced a molecule that had since been put in the editor;** with it off, it kept drawing its frames over the other molecule. It now stops and says so. Projects and jobs made from the editor while a scan viewer was open are worth checking.
- **Wrong picture, up to 5.1.4: an orbital or ESP surface opened while a vibration was playing was drawn over displaced atoms.**
- **Wrong results, up to 5.1.4: a convergence tolerance that is not a number** ("10^-10", "1,0e-10", empty) was replaced by PySCF's default of 1e-9 without a message. It is refused now.
- **Data loss, up to 5.1.4: reloading plugins emptied the project's PySCF settings and result history,** and the next save stored that. With the dialog open, a project opened afterwards showed the previous project's settings. Save your project before you update from 5.1.4.
- **Crash, up to 5.1.4: quitting during a calculation could still end abnormally after plugins had been reloaded.**
- Optimizations with Enable Symmetry failed for point groups such as C3v, Td and D6h.
- A failed or skipped frequency analysis looked like a normal finish. It shows an error now, and the SCF results are kept.
- Rigid scans of linear fragments blamed a ring or used invalid coordinates; the collinear atoms are named now. Angle scans through 180 degrees lost the points after 180.
- After Save As into another folder, a project with a relative output folder pointed to results that were not there. The links are corrected and the plugin asks to save once more. A missing latest result is reported in the log.
- Saving a project while the dialog was closed stored an outdated charge and multiplicity, which switched off Auto Detect on opening.
- "Configure Scan" did nothing after the molecule was replaced by a smaller one, and its button disappeared after File > New when a scan is the default job type.
- A charge outside -5 to +5 is restored when the dialog or project is opened again.
- The warning that a surface belongs to another geometry also appears when the surface is brought back after atoms were moved.
- Cube files were not found when the result path contained brackets, for example `[Ru(bpy)3]`.
- Undo brings back the molecule that was in the editor before a scan frame was shown.
- The log says when imaginary modes are left out of ZPE, H, S and G.

## 5.1.4 — 2026-12-23

From a multi-agent review of the whole plugin.

- **Wrong results, up to 5.1.3: a linear molecule that was not exactly straight was analysed as a non-linear one.** PySCF accepts a rotor as linear only within about 1e-5 Bohr, which an optimized or drawn structure often misses. One bending vibration was missing, and ZPE, entropy, H and G were wrong (N₂O after an optimization: G by 1.6 kcal/mol), while the log said "consistent with a minimum". Frequency results of linear molecules that list 3N−6 modes instead of 3N−5 are worth redoing.
- **Wrong results, up to 5.1.3 (with PySCF versions that take an optical dielectric constant, such as 2.15): solvated TDDFT/TDHF used water's optical dielectric constant for every solvent.** Excitation energies were off by up to about 40 meV in toluene and 30 meV in chloroform (formaldehyde, B3LYP/6-31G); water and methanol were practically right.
- **Wrong results, up to 5.1.3: after an optimization, the final SCF could converge to another electronic state than the one optimized,** so that energy, orbitals and frequencies did not belong to the geometry (singlet O₂ with UHF: 0.05 Eh apart). It now continues from the optimizer's last density and warns if it still ends elsewhere. Closed-shell molecules were not affected in our checks.
- **Wrong results, up to 5.1.3: with point-group symmetry on and the numerical Hessian, the bending vibrations of an exactly linear molecule came out near zero or imaginary** (HCN: 11 instead of 952 cm⁻¹), with ZPE and G to match. Finite differences now run without symmetry. Solvated frequencies need the numerical Hessian, so they were exposed too.
- **Crash, up to 5.1.3: pressing Esc in the dialog during a calculation and opening it again from the menu could abort the whole application,** or lose the result and the log. The running dialog is now shown again.
- A stopped, failed or unconverged optimization is no longer put into the editor as "optimized" when its folder is loaded. Every job folder now has a `job_status.json`; folders without one load as before.
- Opening a project while a calculation ran, and then saving it, replaced its PySCF settings and result history with defaults. Its settings are now applied once the calculation has stopped.
- Opening a project while a result was still loading or cubes were being generated showed a "Busy" warning and never loaded the project's own result. It is now loaded when the worker has finished.
- With a relative output folder, opening a project resolved its result history against the wrong folder.
- An optimization result no longer replaces the molecule in the editor when its atoms were changed during the run; "Load Optimized Structure" still offers it.
- After an optimization or relaxed scan, the log messages of the host and of other plugins disappeared; geomeTRIC had replaced their logging handlers.
- `pyscf_input.py`: scans follow the broken-symmetry solution as the plugin does (H₂ at 3 Å was 0.18 Eh too high), isotopologues such as HDO get their own symmetry number, linear molecules and the SCF after an optimization are treated as above, and a solvated analytic frequency job ends with a message instead of a traceback.
- Restricted open shell: a typed HOMO, HOMO-n or orbital number now means the same orbital as in the list, the diagram and the cube names; SOMO and SOMO-n are accepted, and orbitals the result does not have are refused.
- TDDFT oscillator strengths that could not be computed are shown as "n/a", not as 0. Missing IR intensities are now explained in the log.
- Clicking a cube again redraws it after the frequency viewer or the editor removed its surface. Loading a scan folder closes the frequency viewer.
- The dialog opens with a damaged `settings.json`, and a "false" in it no longer counts as true. Settings changed before closing the dialog are kept, except charge and multiplicity.
- The Auto Detect that runs when the dialog opens no longer turns a UKS/UHF you chose into RKS/RHF for an even number of electrons, which silently ended a broken-symmetry setup. It only takes back a UKS/UHF that it set itself for a radical, and shows no "No molecule loaded" box when the molecule was removed right after opening. The Auto Detect button works as before.
- **Misleading display, up to 5.1.3: TDDFT/TDHF tables did not say that the spin of the states is unknown with an open-shell reference** (UHF/UKS, ROHF/ROKS), where triplets appear among the singlets. The table, the log and `tddft_results.txt` now say so, or say that all states are singlets for a closed-shell reference.
- **Crash, up to 5.1.3: quitting MoleditPy during a calculation could abort the process.** The calculation is now asked to stop, for up to 5 seconds; a step that takes longer ends with the application.
- A surface drawn over a molecule that was moved, distorted or replaced since the calculation is reported in the log and the status bar.
- The frequency viewer stops, with a note, when the molecule in the editor is replaced. It kept drawing the old one over it.
- Orbital numbers and HOMO/LUMO labels that the result does not have are refused for RHF/RKS and UHF/UKS too, before a cube job starts.
- A stopped or partial scan that is loaded again says that it is incomplete, in the log and the window title.
- Pressing Esc in the scan viewer while it played hid the window, and the animation went on moving the molecule in the editor. Esc now closes it like the Close button.
- GIF exports are limited to 50 FPS, the fastest that viewers play as asked. "Freq Scale" says that it does not scale the thermochemistry. The thermochemistry table shows a linear molecule's infinite rotational constant.
- Messages written after Stop reach `pyscf.out`, and a late "finished" or error signal of a stopped job is ignored.

## 5.1.3 — 2026-12-22

- Closing the frequency viewer while it records a GIF stops the export. It kept drawing into the editor, and an animation that was playing before the export started again after closing and kept moving the molecule.
- A second GIF export can no longer be started while one is running.
- Canceling a scan GIF export writes no file; the frames made so far used to be saved and reported as a success.

## 5.1.2 — 2026-12-16

- **Wrong results, up to 5.1.1: with an isotope label (D, 13C, ...) and an ECP basis (def2-* from Rb, ma-def2-*, lanl2dz), every unlabeled atom that carries an ECP got the mass of another element** in frequencies and thermochemistry (lanl2dz Cl got nitrogen's mass, def2 I manganese's). PySCF looks up an unlisted atom's mass by its ECP-reduced charge once `mol.nucprop` is set; every atom's mass is now given explicitly. Frequency jobs that combined both are worth redoing.
- **Wrong geometry, up to 5.1.1: running a job while the frequency viewer showed a mode, or played its animation, submitted the displaced geometry.** Run now closes the viewer first, which puts the editor's structure back.
- Rigid scans keep the points already computed when Stop is pressed or a point fails, as relaxed scans do; the CSV and trajectory used to be lost.
- The TDDFT table opens when a state has no excitation energy (saved as null), showing "n/a".
- Exporting a frequency GIF now reports when no frame could be captured instead of doing nothing.
- A finished signal from an older calculation thread is now ignored by comparing the worker itself; the previous `sender()` check never fired through queued callbacks.
- Restricted open shell: the doubly occupied orbitals below the SOMOs are now named from the highest of them (SOMO, SOMO-1, HOMO, HOMO-1, ...) in the orbital list, the energy diagram and cube file names; the highest was "HOMO-2" under two SOMOs.

## 5.1.1 — 2026-12-13

Scientific accuracy and state-integrity fixes from full-codebase audit (#22):

- **Wrong results, up to 5.1.0: broken-symmetry UHF/UKS relaxed scans could miss symmetry breaking at the optimized step geometry.** The final SCF on `mol_eq` called `step_mf.kernel()` directly instead of `_scan_point_scf()`, trapping points past the Coulson–Fischer crossing (or step 0 with no checkpoint) on the higher-energy restricted solution.
- **Wrong display, up to 5.1.0: imaginary vibrational frequencies bled into the broadened IR spectrum curve.** `SpectrumWidget.recalc_curve()` now skips `f <= 0` and non-finite modes to match the stick plot and `y_scale()`.
- **Wrong results, up to 5.1.0: asymmetric isotopologues (e.g. HDO, CH₃D) inherited the parent molecule's rotational symmetry number σ,** shifting rotational entropy and Gibbs free energy (`S_rot`, `S_tot`, `G_rot`, `G_tot`). `rotational_symmetry_number()` now distinguishes custom `mol.nucprop` isotope masses.
- TDDFT/TDHF: complex or `NaN` excitation energies from unstable ground states no longer raise `TypeError` or write invalid `NaN` JSON (`tddft_results.json` now uses `_json_safe`).
- Solvation: `_resolve_solvent_eps()` is now case-insensitive, logs a warning when falling back to Water for an unrecognized solvent name, and shares a single `_use_solvent()` predicate across SCF, logging, and script generation.
- Generated `pyscf_input.py`: Frequency scripts now apply the same rotational symmetry tolerance (`1e-2` Bohr) and numerical-Hessian `conv_tol_grad` tightening as the plugin.
- State & UI fixes: loading another project with the dialog open now clears stale visualization state (`optimized_xyz`, `chkfile_path`, actors) and `scan_params`; per-molecule `scan_params` are no longer saved into global defaults; `find_somo_indices` handles non-aufbau occupations; `EnergyDiagramDialog` double-click preserves a minimum span when `homo_energy == lumo_energy`; `spin_density.cube` properly disables the `"Spin Density"` checkbox; `LoadWorker` handles checkpoints without an `"scf"` group; `ScanResultsDialog._reference_energy()` ignores `NaN` energies; and `auto_detect_charge_spin` handles formal charges outside `[-5, +5]`.

## 5.1.0 — 2026-12-12

Display fixes. The numbers the calculations produce were already right; these
fixes stop the results window from showing them wrongly or out of date.

- **Wrong display, up to 5.0.4: a single-point, frequency or TDDFT job
  replaced the molecule in the editor with the checkpoint geometry,** losing
  edits made since. Only optimizations (or an explicit load of a folder) now
  update the editor, and "Load Optimized Structure" is offered only for
  optimizations.
- **Wrong display, up to 5.0.4: the results panel could name one folder while
  showing another.** A failed load kept the previous result under the new
  folder name, a scan job left analysis pointed at the previous result, and
  reopening a project could auto-load an older result because the history did
  not move re-loaded folders to the end (it is now also capped at 10).
- **Wrong display, up to 5.0.4: unconverged TDDFT states were listed like
  converged ones.** The table, the saved JSON, the text summary and the CSV
  now carry a converged flag and mark unconverged states. Zero or near-zero
  excitation energies (|E| <= 0.05 eV) get no wavelength and a warning, and a
  TDDFT run that fails is reported as an error instead of only being logged.
- **Wrong display, up to 5.0.4: opening a scan could change the molecule's
  charge or radical state** (a methyl radical became CH3-). The scan viewer now
  keeps the document's bonds, charges and radicals, and the document follows
  the view after Dynamic Bonds is turned off again.
- **Wrong display, up to 5.0.4: normal modes were animated on the wrong atoms
  when the editor's atom order differed from the job,** and a different atom
  count raised an error. A mismatch now disables the animation with a note;
  the frequency list and spectrum still work.
- **Wrong display, up to 5.0.4: the thermochemistry table rounded entropies and
  heat capacities to six decimals of Eh/K** (S_tot read 0.000072). They are now
  in J/(mol K), rows have readable labels, and CSV export keeps full precision.
- **Wrong display, up to 5.0.4: a relaxed scan with no successful point was
  reported as a success,** and some rigid-scan setup failures still wrote
  results. These now end as errors; an incomplete relaxed scan warns.
- IR spectrum: the curve is sampled finely enough for narrow broadening, sticks
  and curve share one scale, and the default range extends past the highest
  frequency (X–H stretches above 4000 cm⁻¹ were hidden).
- ESP maps: the colour range is symmetric about zero by default and with Fit,
  Fit and Min/Max are no longer clamped, Min > Max no longer falls back to the
  data range, and the colour bar is labelled "ESP (a.u.)". Unreadable cubes,
  failed ESP/density pairs and ESP cubes that do not cover the surface are
  reported in the panel, and multi-dataset cubes say which dataset is shown.
- Energy diagram: degenerate levels are drawn side by side and each is
  clickable, Hartree ticks no longer repeat, labels no longer overlap the axis
  in two-column mode, Save PNG adds the extension and reports failures, and the
  ROKS singly occupied orbital is called SOMO everywhere, including its cube
  file name.
- Orbital list: each cube is loaded once per selection and re-clicking keeps
  the isovalue; UHF and ROKS cubes that already exist are greyed out; ROKS
  with several unpaired electrons lists SOMO, SOMO-1, …; LUMO+n items stop at
  the number of orbitals.
- Scan plot: the hover tooltip works, step numbers match the CSV, a cleared
  highlight stays cleared, and Save CSV puts the unit in the header.
- Frequency window: closing it redraws the restored molecule, changing the
  frequency scale keeps the selected mode, and the play button resets.

## 5.0.4 — 2026-12-12

- **Wrong results, up to 5.0.3: def2, ma-def2 and LANL2 basis sets ran
  without their effective core potentials.** Heavy atoms (Rb and beyond for
  def2) were computed with a valence-only basis and no core, giving
  meaningless energies and geometries. The matching ECP is now applied;
  light atoms stay all-electron. Jobs with heavy atoms and these basis sets
  should be recomputed.
- **Wrong results, up to 5.0.3: an optimization that did not converge was
  reported as converged.** Geometry optimizations (geomeTRIC and Berny) and
  each step of a relaxed scan now report non-convergence in the log and the
  results, and frequencies run after an unconverged optimization check the
  gradient first. Optimized geometries, frequencies and relaxed scans from
  earlier versions whose log shows the step limit was reached should be
  rechecked.
- **Wrong results, up to 5.0.3: broken-symmetry singlet scans fell back to
  the restricted solution after the first point,** and point-group symmetry
  could undo the broken-symmetry initial guess in any job. Each scan point
  now keeps the lower broken-symmetry solution, and symmetry is turned off
  when it would remove the guess. Broken-symmetry scans and jobs run with
  symmetry should be recomputed.
- **Wrong results, up to 5.0.3: thermochemistry used a rotational symmetry
  number of 1 for symmetric molecules** whose geometry was not symmetric to
  1e-5 Bohr (almost every real geometry), overestimating the entropy by
  R ln(sigma) and shifting G. The symmetry number is now detected with a
  realistic tolerance. Gibbs energies and entropies of symmetric molecules
  should be recomputed.
- **Wrong results, up to 5.0.3: a frequency job at a non-stationary
  geometry reported its modes as a minimum or transition state.** The
  gradient is now checked and the imaginary-mode verdict is withheld when
  the geometry is not stationary.
- **Wrong results, up to 5.0.3: "LDA" ran Slater exchange without
  correlation.** It now runs SVWN (LDA exchange plus VWN correlation). LDA
  results should be recomputed.
- **Wrong results, up to 5.0.3: charge and spin restored from a saved
  project were overwritten by the automatic charge detection,** and the
  charge field was not rechecked after the molecule was edited. Restored
  values are now kept, and a calculation asks for confirmation when the
  charge field differs from the molecule's formal charge.
- **Wrong results, up to 5.0.3: loading a result geometry could change
  radicals and charges** by re-perceiving bonds. When the atoms and
  connectivity are unchanged, only the coordinates are replaced now.
- **Wrong results, up to 5.0.3: the dipole moment of an ion depended on
  where the molecule sat in the editor.** It is now taken about the centre
  of mass.
- **Wrong results, up to 5.0.3: a numerical-Hessian frequency job left the
  last displaced geometry in its checkpoint,** so orbitals and properties
  loaded from it afterwards belonged to that geometry. The reference SCF is
  written back at the end.
- **Wrong results, up to 5.0.3: a relaxed-scan point whose final SCF
  failed kept the previous point's energy.** Such a point is now dropped.
- A saved scan is rejected when the atoms were renumbered, not only when the
  molecule changed, so its atom indices cannot point at other atoms.
- A dispersion correction that has no parameters for the chosen functional
  is reported before the job starts instead of failing afterwards.
- A rigid scan that cannot generate any point (atoms in a ring or not bonded)
  now reports an error instead of finishing empty.
- The relative scan plot uses the lowest converged point as its zero and
  highlights the selected frame.
- Setting threads back to 0 restores the default thread count; saving a
  project captures the open dialog's settings; resetting clears charge, spin
  and the scan; a molecule without 3D coordinates no longer crashes the run
  button.
- **Wrong results, up to 5.0.3: isotope labels (D, 13C, ...) were ignored.**
  Frequencies and thermochemistry always used the most common isotope's
  mass. Labelled atoms now use their isotope mass.
- **Wrong results, up to 5.0.3: hydrogens kept only as implicit counts were
  dropped from the calculation,** silently turning the molecule into a
  radical. A calculation now asks before it runs on such a structure.
- **Wrong results, up to 5.0.3: a TDDFT state with zero or negative
  excitation energy got a negative or infinite wavelength.** It is now shown
  as n/a with a warning that the ground state is unstable.
- **Wrong results, up to 5.0.3: numerical-Hessian frequencies used the
  default SCF convergence,** which is too loose for finite differences. The
  displaced SCFs now converge to 1e-10, and a coarse DFT grid is warned
  about.
- **Wrong results, up to 5.0.3: scan atoms picked without the measurement
  tool were taken in selection order,** so an angle or dihedral could be
  measured around the wrong atom. The order now follows the bonds, and an
  ambiguous selection is refused.
- Frequency jobs now report IR intensities (km/mol), shown in the
  frequency list with an IR spectrum. They need a Numerical Hessian with a
  solvent and are not available for ROHF/ROKS with the analytic Hessian.
- Vibrational modes are animated on the geometry they were computed on, and
  every mode is scaled to the same maximum displacement.
- A geometry optimization with point-group symmetry no longer moves the
  molecule away from where it sat in the editor.
- Cube files (MEP, density, orbitals) use a wider margin, so diffuse
  orbitals and anions are no longer cut off at the box edge.
- ROHF/ROKS energy diagrams show separate alpha and beta levels.
- Spin-density surfaces open at an isovalue suited to spin density.
- The saved input script now reproduces the whole job (optimization,
  frequencies with thermochemistry, TDDFT and both scan types), not only the
  single-point energy.
- PySCF's timer level is restored after a job; settings that cannot be
  restored as saved are reported in the log; loading a project refreshes an
  open dialog; the scan dialog says the point count includes both ends and
  shows the step size.

## 5.0.3 — 2026-10-31

- **Wrong results, 5.0.2 and earlier, under numeric locales that use a comma
  decimal separator: result geometries were loaded with their fractional
  coordinates lost.** XYZ coordinates are now parsed in Python and assigned
  directly to the RDKit conformers instead of going through
  `MolFromXYZBlock`, whose parsing followed the system locale. This affected
  geometry loading from results and rigid surface scans; PDB loading is
  unchanged. Geometries imported under such a locale with an earlier version
  should be reloaded.
- Cube files are validated against analytic reference fields, so a cube whose
  coordinates or data sets do not belong together is rejected instead of
  rendered.
- Release tooling: a Zenodo archive draft left behind by a failed run is
  preserved and resumed instead of being replaced.

## 5.0.2 — 2026-10-23

- Cube files written with Fortran-style `D` exponents (for example
  `1.0D+00`) in the header, atom lines or data now parse; before, such a cube
  failed to load.
- A property cube that does not cover the complete density surface is now
  reported as an error instead of being mapped onto the surface using a stale
  grid left over from a previous file.
- Further result-loading and visualization fixes from a follow-up audit of
  the calculation results.

## 5.0.1 — 2026-10-21

- Calculation and property workers deliver their results through typed
  GUI-thread slots, so a finished job's results can no longer be lost or
  delivered to the wrong place when jobs complete in quick succession.

## 5.0.0 — 2026-10-19

- Migrated to PySide6 for MoleditPy 5. The supported MoleditPy range is now
  5.0.0 through 5.x; use 4.0.4 with MoleditPy 4.

## 4.0.4 — 2026-10-09

- **Wrong results, 4.0.0 to 4.0.3: the broken-symmetry initial guess was
  bypassed for TDDFT, scan and geometry-optimization jobs.** The
  symmetry-broken density was only supplied on the plain SCF path, so a
  singlet UHF/UKS job with Break Initial Guess Symmetry enabled could run
  those job types on the restricted solution. Broken-symmetry initialization
  is now applied throughout job dispatch. TDDFT, scan and optimization
  results for such jobs from 4.0.0–4.0.3 should be recomputed.
- **Wrong results, up to 4.0.3: thermochemistry from a previously viewed job
  stayed attached to the next result.** Loading an energy-only result after
  a frequency result could show the old job's Gibbs energy, ZPE and
  conditions under the new result. All per-result data is now cleared before
  a new result is shown.
- Stopping a calculation is now cooperative: workers are retained until
  their threads actually finish, dialog teardown is deferred, and the
  process-wide output capture is serialized, so overlapping jobs can no
  longer write into each other's logs or leave the host's output routed to a
  finished job.
- Malformed and oversized cube files are rejected before rendering, scan
  coordinates and atom selections are validated against the current
  molecule, and calculation directories are allocated atomically.
- The TDDFT state count is persisted in project settings, imported
  calculation geometry is marked as modified, and the generated PySCF input
  scripts are reproducible and safely quoted.
- Fixes from a full audit of the 4.0.3 code (AUDIT_REPORT.md), with a
  follow-up rescan (RESCAN_REPORT.md) confirming all findings addressed.

## 4.0.3 — 2026-09-24

- Release tooling only: the Zenodo archiving no longer invents a value for
  an undated "updated" date. No change to calculations.

## 4.0.2 — 2026-09-24

- Plugin metadata aligned with the MoleditPy plugin registry. No change to
  calculations.

## 4.0.1 — 2026-09-24

- pyscf-dispersion is listed as an optional dependency, matching the D3/D4
  dispersion options added in 4.0.0.
- Release tooling: a Zenodo new-version draft left unpublished by an earlier
  run is resumed instead of duplicated.

## 4.0.0 — 2026-09-24

- **Wrong results, 3.x: a solvated job was only solvated in scans.** The
  solvent model was applied to the scan mean-field objects but not to the
  job's own, so single-point, optimization and frequency jobs ran in the gas
  phase while reporting a solvent. The solvent is now applied to the job's
  mean-field object. Solvated non-scan results from 3.x should be recomputed.
- **Wrong results, 3.x: the SCF that follows a geometry optimization ran at
  the starting geometry with default settings.** It now runs at the
  optimized geometry with the user's method, basis and options, so the
  reported final energy belongs to the optimized structure.
- **Wrong results, 3.x: TDDFT excitation energies were not read from the
  TDDFT result object,** and unconverged states were indistinguishable from
  converged ones. Energies are now read from `td.e` and unconverged states
  are flagged.
- New options: dispersion corrections (D3/D4, via the optional
  pyscf-dispersion package; choosing one without the package is a clear
  error rather than a silent omission), thermochemistry temperature and
  pressure, an Analytic / Numerical Hessian choice for frequency jobs, and
  frequencies computed in solvent where PySCF provides a solvent Hessian.
- The Enable Symmetry checkbox is now honoured, the Break Initial Guess
  Symmetry setting is saved and restored with the job, and the functional
  list no longer offers entries PySCF cannot run (such as `wb97x-d`).
- An Energy or Optimization job whose SCF does not converge now says so,
  dipole moment and Mulliken charges are reported after the SCF, and the
  number of imaginary modes is checked against the job's target (minimum or
  transition state).
- Each scan point gets its own configured mean-field object seeded from its
  neighbour, relaxed dihedral scans stay on the target's branch, scan
  profiles label their axis with what was scanned, and scan convergence
  survives a reload and is shown on the plot.
- Bond orders of a loaded geometry are perceived with the molecule's charge,
  ROHF/ROKS results are recognized by the occupation format PySCF actually
  writes, the Hartree-to-eV factor is taken from `pyscf.data.nist`, and the
  generated `pyscf_input.py` reproduces the job as a runnable script.
- A real-PySCF test suite (tests_real/) now runs every calculation option
  against a live PySCF reference in CI, alongside the mocked suite and new
  real-Qt GUI tests. Includes the correctness work originally prepared as
  3.4.0, which was never released separately.

## 3.3.3 — 2026-09-22

- Releases are now archived to Zenodo automatically when a release is
  published. Documentation and badges only; no change to calculations.

## 3.3.2 — 2026-07-29

- **Wrong results, all earlier versions: MO cube files lost their first
  atom, and cubes holding several orbitals mixed them together.** The cube
  parser skipped a line before the atom block whenever the atom count was
  negative, consuming the first atom instead of the DSET_IDS line that
  follows the atoms — a three-atom cube came back as two atoms and rendered
  with an atom missing. With several data sets, the values are interleaved
  point by point, but the parser simply took the first block of values,
  which belongs to no single orbital. The DSET_IDS block is now parsed after
  the atoms and the data de-interleaved, so every atom survives and each
  orbital's values are its own. Orbital cubes rendered with an earlier
  version should be regenerated.

## 3.3.1 — 2026-07-29

- **Wrong results, 1.5.0 to 3.3.0: a scan point whose final SCF failed was
  recorded as 0.0 Ha** when no previous energy was available, drawing a
  spike of tens of Hartree into the potential-energy profile as if it were
  a real feature. Such a point is now dropped with a message.
- Scan points are checked for SCF convergence before they are recorded;
  both scans store a `converged` flag, the rigid scan's CSV has a Converged
  column, and the relaxed scan no longer logs "OK Converged" for a point
  whose SCF failed.
- Saved scans reload again: the loader returned the CSV's capitalized
  headers while the results viewer reads lower-case keys, so reloading any
  saved scan raised an error.

## 3.3.0 — 2026-07-29

- **Wrong results, all earlier versions with the option: "Break Initial
  Guess Symmetry" never broke symmetry.** The initial guess was built with
  population-analysis routines whose return value is not a density matrix,
  so every attempt raised, was logged as a warning, and fell back to a plain
  SCF — after the log had already announced that symmetry breaking was being
  applied. Singlet diradical and antiferromagnetically coupled calculations
  silently returned the spin-restricted solution. The guess now follows
  PySCF's standard recipe, draining the beta density from the first atom so
  the SCF can relax into the broken-symmetry state. Note that UHF/UKS
  singlet jobs with the option on (the default) can now find the lower
  broken-symmetry solution instead of the restricted one; a genuinely
  closed-shell system relaxes back to the restricted answer.
- The trigger was also inverted: it fired only for higher multiplicities,
  where there is no symmetry left to break, and skipped multiplicity 1,
  which is exactly the case that needs it. It now applies to unrestricted
  methods at multiplicity 1.
- The thermochemistry dialog described its numbers as "standard conditions"
  even when the job had been run at a user-chosen temperature and pressure;
  it now reports the conditions actually used.
- A latent error in the numerical-Hessian fallback, which scaled
  already-Bohr coordinates by the Ångström-to-Bohr factor a second time,
  was removed.

## 3.2.1 — 2026-07-22

- Two visualization-tab bugs fixed, and the supported operating systems are
  declared (macOS, Linux, WSL — PySCF does not run on native Windows).
- Large additions to the test suite, bringing the GUI, calculation tab,
  utilities, scan dialog and scan results to near-full coverage.

## 3.2.0 — 2026-07-09

- Live results labelled ROKS/ROHF jobs with the wrong method type; the
  label now follows the occupations PySCF reports.
- A calculation whose saved configuration omits the job type no longer
  fails with a TypeError.
- Loading a result honours the stop request, starting an analysis is
  guarded against a worker that is already running, and stale visualization
  and scan state is cleared when the document is reset.
- Swapping the current molecule for a scan result marks the project as
  modified, so the change is no longer lost silently on close.

## 3.1.1 — 2026-07-04

- Documentation and packaging: the release package includes the README and
  license, and mojibake in the README was repaired. No change to
  calculations.

## 3.1.0 — 2026-06-22

- Internal refactoring throughout the plugin, with the calculation worker
  rewritten in stages to remove duplicated logic; several worker bugs found
  during the refactor were fixed. No intended change to results.

## 3.0.0 — 2026-06-20

- Rebuilt on MoleditPy's PluginContext API: the plugin no longer reaches
  into main-window internals (state, IO and 3D managers) directly, and the
  supported MoleditPy version was updated accordingly.
- Repository gained a security policy, contributing guidelines and a code of
  conduct, and the test suite checks statically that the plugin only uses
  the public plugin API.

## 2.3.0 — 2026-04-13

- Fixed the instability when a calculation was stopped, reworked around the
  host's StateManager so dirty-state handling follows the current MoleditPy
  architecture.
- The test suite grew substantially, including an end-to-end mocked
  single-point run and coverage for the workers, spectrum and energy-diagram
  components.

## 2.2.0 — 2026-04-11

- Fixed a crash when rendering molecular orbitals.

## 2.1.0 — 2026-04-11

- Code-wide clean-up across all modules; no change in behaviour.

## 2.0.0 — 2026-04-02

- Updated for MoleditPy 3.0.0.

## 1.7.1 — 2026-01-19

- Calculation worker fixes; no new features.

## 1.7.0 — 2026-01-19

- Numerical Hessian evaluation added to the calculation worker, for
  frequency and transition-state work where an analytic Hessian is not
  available, together with a geomeTRIC scanner path for scans.

## 1.6.3 — 2026-01-18

- The SN2 reaction and transition-state tutorial was updated; no
  significant change to calculations.

## 1.6.2 — 2026-01-18

- Calculation-tab refinements.

## 1.6.1 — 2026-01-18

- Fixes and improvements across the calculation tab, scan results and
  worker.

## 1.6.0 — 2026-01-17

- Transition-state calculations added.

## 1.5.0 — 2026-01-17

- Potential-energy scans added, with a scan dialog and a results viewer
  that plots the profile and steps through the structures.
- A TDDFT results table was added, and the dialog was reorganized into
  Calculation and Visualization tabs, with the orbital energy diagram as a
  separate component.

## 1.4.5 — 2026-01-16

- Dialog fixes and refinements.

## 1.4.4 — 2026-01-16

- Dialog fixes and refinements.

## 1.4.3 — 2026-01-16

- Dialog fixes and refinements.

## 1.4.2 — 2026-01-16

- Dialog fixes and refinements.

## 1.4.1 — 2026-01-16

- Broad updates across the dialog, worker, frequency viewer and orbital
  visualization.

## 1.4.0 — 2026-01-16

- Open-shell support was worked over: charge and spin are detected
  automatically from the molecule, SOMOs are identified for unrestricted
  results, and inconsistent spin settings are validated before a job
  starts.
- Large expansion of the calculation worker and dialog.

## 1.3.3 — 2026-01-15

- Small dialog fix.

## 1.3.2 — 2026-01-15

- Small dialog addition.

## 1.3.1 — 2026-01-15

- Re-release of 1.3.0 with no code changes.

## 1.3.0 — 2026-01-15

- Loaded results can be analysed on demand: individual orbital cubes are
  generated for a chosen orbital, and specific analyses can be run against
  a loaded result folder without repeating the whole calculation.

## 1.2.4 — 2026-01-10

- Small dialog adjustments.

## 1.2.3 — 2026-01-10

- Continued rework of the main dialog and result display.

## 1.2.2 — 2026-01-09

- Further work on the dialog, frequency viewer and worker.

## 1.2.1 — 2026-01-09

- Dialog fixes.

## 1.2.0 — 2026-01-09

- The frequency viewer was rebuilt: the IR spectrum is plotted from the
  calculated intensities with a scaling control, and normal-mode animation
  can be exported as a GIF.

## 1.1.0 — 2026-01-09

- Result folders from earlier calculations can be loaded back for
  visualization and analysis, instead of only viewing a job's results in
  the session that ran it.

## 1.0.0 — 2026-01-09

- Initial release. Single-point energy, geometry optimization and frequency
  jobs with RHF, UHF, RKS and UKS (DFT) methods and standard functionals
  such as B3LYP and PBE, with control over basis set, charge and spin,
  symmetry, SCF cycles and convergence, threads and memory.
- Interactive orbital energy diagram, molecular-orbital and property
  analysis, and thermochemistry (enthalpy, entropy, Gibbs energy, ZPE) from
  frequency jobs.
- Every calculation runs in its own output folder (`output/job_1`,
  `job_2`, …) with the full PySCF output captured to the GUI log and to
  `pyscf.out`, and inputs, checkpoints and cube files kept inside that
  folder.
