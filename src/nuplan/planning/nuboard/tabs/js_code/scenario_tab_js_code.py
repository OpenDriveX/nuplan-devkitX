from dataclasses import dataclass

from bokeh.models.callbacks import CustomJS


@dataclass(frozen=True)
class ScenarioTabLoadingJSCode:
    """JS when loading simulation in the scenario tab."""

    @classmethod
    def get_js_code(cls) -> CustomJS:
        """Get js code."""
        return CustomJS(
            args={},
            code="""
                const target = (cb_obj && cb_obj.origin) ? cb_obj.origin : cb_obj;
                if (target) target.tags = [window.outerWidth, window.outerHeight];
                const loading = document.getElementById('scenario-loading');
                if (loading) loading.style.visibility = 'visible';
                const plotSection = document.getElementById('scenario-plot-section');
                if (plotSection) plotSection.style.visibility = 'hidden';
                const form = document.getElementById('scenario-setting-form');
                if (form) form.style.display = 'none';
            """,
        )


@dataclass(frozen=True)
class ScenarioTabUpdateWindowsSizeJSCode:
    """JS when updating window size in the scenario tab."""

    @classmethod
    def get_js_code(cls) -> CustomJS:
        """Get js code."""
        return CustomJS(
            args={},
            code="""
                const target = (cb_obj && cb_obj.origin) ? cb_obj.origin : cb_obj;
                if (target) target.tags = [window.outerWidth, window.outerHeight];
            """,
        )


@dataclass(frozen=True)
class ScenarioTabLoadingEndJSCode:
    """JS when loading simulation is done in the scenario tab."""

    @classmethod
    def get_js_code(cls) -> CustomJS:
        """Get js code."""
        return CustomJS(
            args={},
            code="""
                const loading = document.getElementById('scenario-loading');
                if (loading) loading.style.visibility = 'hidden';
                const plotSection = document.getElementById('scenario-plot-section');
                if (plotSection) plotSection.style.visibility = 'visible';
                const overlay = document.getElementById('overlay');
                if (overlay) overlay.style.display = 'none';
            """,
        )
