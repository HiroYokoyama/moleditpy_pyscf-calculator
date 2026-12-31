# First-party code: GPLv3 with the permission in GEOMETRIC_EXCEPTION.
# Separately installed dependencies retain their own license terms.
PLUGIN_NAME = "PySCF Calculator"
PLUGIN_VERSION = "5.1.7"
PLUGIN_AUTHOR = "HiroYokoyama"
PLUGIN_DESCRIPTION = "Perform PySCF quantum chemistry calculations directly in MoleditPy. Features: Single Point Energy (RHF/UHF/DFT), Geometry Optimization (GeomeTRIC/Berny), Frequency Analysis, and interactive 3D visualization of Molecular Orbitals (HOMO/LUMO) and Electrostatic Potential (ESP) mapped on Density surfaces."
PLUGIN_DEPENDENCIES = ["pyscf", "geometric", "numpy"]
# Extra features only; the Plugin Installer lists these and copies an install
# command, it never installs them. Do not install pyscf-dispersion on Apple
# Silicon: it has no arm64 wheel and the fallback (1.0.0) breaks
# `import pyscf` -- see README.
PLUGIN_OPTIONAL_DEPENDENCIES = ["pyscf-dispersion", "pyberny"]
PLUGIN_SUPPORTED_MOLEDITPY_VERSION = ">=5.0.0, <6.0.0"
PLUGIN_SUPPORTED_OS = ["macOS", "Linux", "WSL"]  # pyscf has no native Windows support

from .gui import PySCFDialog, follow_save_as


class _SettingsStore(dict):
    """Settings dict that reports itself visible to MoleditPy's window registry."""

    def isVisible(self):
        return True


# Global settings state (persisted in project file)
PLUGIN_SETTINGS = _SettingsStore()


def initialize(context):
    """
    Initialize the PySCF plugin.
    """
    # The host runs this again on "Reload plugins", with a new module. It keeps
    # the registered windows, so the settings stay there, also for an open dialog.
    global PLUGIN_SETTINGS
    kept = context.get_window("settings")
    if not isinstance(kept, dict):
        kept = getattr(context.get_window("dialog"), "settings", None)
    if isinstance(kept, dict):
        if callable(getattr(kept, "isVisible", None)):
            PLUGIN_SETTINGS = kept
        else:
            PLUGIN_SETTINGS = _SettingsStore(kept)
            dlg = context.get_window("dialog")
            if dlg is not None and getattr(dlg, "settings", None) is kept:
                dlg.settings = PLUGIN_SETTINGS
                calc_tab = getattr(dlg, "calc_tab", None)
                if calc_tab is not None and getattr(calc_tab, "settings", None) is kept:
                    calc_tab.settings = PLUGIN_SETTINGS
    context.register_window("settings", PLUGIN_SETTINGS)

    # --- Persistence Logic ---
    def save_project_state():
        # The dialog writes its controls into PLUGIN_SETTINGS only after a run
        # or a result load; read them now so a save keeps what is on screen.
        dlg = context.get_window("dialog")
        if dlg is not None and hasattr(dlg, "update_internal_state"):
            try:
                dlg.update_internal_state()
            except RuntimeError:  # the dialog's widgets are already gone
                pass
        follow_save_as(context, PLUGIN_SETTINGS)
        return PLUGIN_SETTINGS

    def load_project_state(data):
        PLUGIN_SETTINGS.clear()
        PLUGIN_SETTINGS.update(data)
        # An open dialog would otherwise keep showing the previous project's
        # settings, and the next save would write them over the loaded ones.
        dlg = context.get_window("dialog")
        if dlg is None or not hasattr(dlg, "on_project_loaded"):
            return
        try:
            dlg.on_project_loaded()
        except RuntimeError:  # the dialog's widgets are already gone
            pass

    context.register_save_handler(save_project_state)
    context.register_load_handler(load_project_state)

    # --- UI ---
    def handle_reset():
        # 1. Clear Global Settings (Model)
        # charge / spin / scan belong to the discarded molecule; keeping them
        # would also stop the next dialog from auto-detecting the new one's.
        for key in (
            "associated_filename",
            "calc_history",
            "struct_source",
            "charge",
            "spin",
            "scan_params",
        ):
            PLUGIN_SETTINGS.pop(key, None)

        # 2. Reset Dialog UI (View)
        dlg = context.get_window("dialog")
        if dlg is not None and hasattr(dlg, "on_document_reset"):
            try:
                dlg.on_document_reset()
            except RuntimeError:  # the dialog's widgets are already gone
                pass

    context.register_document_reset_handler(handle_reset)

    def show_dialog():
        dlg = context.get_window("dialog")
        if dlg is not None:
            try:
                # Esc only hides the dialog and its calculation goes on. Qt sends
                # a hidden dialog no closeEvent: replacing it would destroy the
                # running thread, which aborts the whole application.
                hidden = getattr(dlg, "closing", True) is False and not dlg.isVisible()
                if hidden:
                    dlg.show()
                    dlg.apply_pending_settings()
                    if hasattr(dlg, "_run_deferred_auto_detect"):
                        dlg._run_deferred_auto_detect()
                if hidden or dlg.isVisible():
                    dlg.raise_()
                    dlg.activateWindow()
                    return
                if dlg.close() is False:
                    dlg.show()
                    dlg.raise_()
                    return  # A calculation is still exiting safely.
                dlg.deleteLater()
            except RuntimeError:
                pass
            # Unregister the stale window so it doesn't block creation of a new one
            context.register_window("dialog", None)

        mw = context.get_main_window()
        new_dlg = PySCFDialog(
            mw, context, settings=PLUGIN_SETTINGS, version=PLUGIN_VERSION
        )
        context.register_window("dialog", new_dlg)
        new_dlg.show()

    # Register the menu action
    context.add_menu_action("Extensions/PySCF Calculator...", show_dialog)
